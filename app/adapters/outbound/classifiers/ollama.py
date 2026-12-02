"""Backend sin GPU: un modelo genérico servido por Ollama, en modo zero-shot.

NO es el modelo de la TIC (Qwen2.5-3B + QLoRA ES+ECU). Sirve para que staging, que no
tiene GPU, clasifique con un modelo real en lugar del léxico del mock.
Sus métricas no se han medido contra EcuHate-es: no usar para evaluar la tesis.

- Probabilidad: se pide una sola palabra (SI/NO) y se leen los logprobs del primer token;
  p_odio = P(SI) / (P(SI) + P(NO)). Si el servidor no devuelve logprobs, se usa la
  respuesta como 1.0 / 0.0.
- Explicación: solo cuando p_odio >= 0.5, una segunda llamada pide las palabras del texto
  que lo hacen ofensivo; se reparten la saliencia a partes iguales. Es lo que dice el modelo,
  no una medida de atribución como el gradiente del backend Qwen.
"""

from __future__ import annotations

import json
import logging
import math
import urllib.error
import urllib.request

from app.application.ports import ClassificationResult, ClassifierUnavailable, HateSpeechClassifier
from app.domain.xai import normalizar, palabras, top_palabras

logger = logging.getLogger(__name__)

CRITERIO = (
    "Eres un clasificador de discurso de odio en español de Ecuador. Discurso de odio es un "
    "ataque, insulto, deshumanización, burla o amenaza contra personas por su raza, etnia, "
    "nacionalidad, origen regional, religión, género, orientación sexual o discapacidad, "
    "incluidos los términos despectivos usados en Ecuador. Las críticas políticas, las "
    "opiniones y las groserías que no atacan a un grupo NO son discurso de odio."
)

PROMPT_CLASIFICAR = (
    CRITERIO + "\nResponde solo SI si el texto es discurso de odio, o NO si no lo es."
    "\nTexto: {texto}"
)

PROMPT_EXPLICAR = (
    CRITERIO + "\nEl siguiente texto fue clasificado como discurso de odio. Devuelve un JSON "
    '{{"palabras": [...]}} con las palabras exactas del texto (máximo {k}) que lo hacen '
    "ofensivo, de la más a la menos ofensiva.\nTexto: {texto}"
)


def _es_si(token: str) -> bool:
    return token.strip().lower().startswith("s")


def _es_no(token: str) -> bool:
    return token.strip().lower().startswith("n")


class OllamaClassifier(HateSpeechClassifier):
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        keep_alive: str = "30m",
        top_k: int = 8,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.top_k = top_k
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def device(self) -> str:
        return f"cpu (ollama {self.model})"

    # ------------------------------------------------------------------ http
    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise ClassifierUnavailable(f"Ollama no disponible ({path}): {exc}") from exc

    def _generate(self, prompt: str, **extra) -> dict:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, **extra.pop("options", {})},
            **extra,
        }
        return self._request("/api/generate", payload)

    # ------------------------------------------------------------------ ciclo de vida
    def load(self) -> None:
        """Comprueba que Ollama tenga el modelo. Si Ollama aún no responde (arranque en
        paralelo) no falla: cada /classify devolverá 503 hasta que responda."""
        try:
            tags = self._request("/api/tags")
        except ClassifierUnavailable as exc:
            logger.warning("%s; se reintentará en cada clasificación", exc)
        else:
            nombres = {m.get("name") for m in tags.get("models", [])}
            if self.model not in nombres:
                raise RuntimeError(
                    f"Ollama no tiene el modelo '{self.model}' (disponibles: {sorted(nombres)})"
                )
        self._ready = True

    # ------------------------------------------------------------------ inferencia
    def _p_odio(self, text: str) -> float:
        r = self._generate(
            PROMPT_CLASIFICAR.format(texto=text),
            logprobs=True,
            top_logprobs=10,
            options={"num_predict": 1},
        )
        tops = (r.get("logprobs") or [{}])[0].get("top_logprobs") or []
        p_si = sum(math.exp(t["logprob"]) for t in tops if _es_si(t["token"]))
        p_no = sum(math.exp(t["logprob"]) for t in tops if _es_no(t["token"]))
        if p_si + p_no > 0:
            return p_si / (p_si + p_no)
        respuesta = r.get("response", "")
        if _es_si(respuesta):
            return 1.0
        if _es_no(respuesta):
            return 0.0
        raise ClassifierUnavailable(f"Respuesta inesperada de Ollama: {respuesta!r}")

    def _palabras_ofensivas(self, text: str) -> list[str]:
        r = self._generate(PROMPT_EXPLICAR.format(texto=text, k=self.top_k), format="json")
        try:
            lista = json.loads(r.get("response") or "{}").get("palabras", [])
        except (ValueError, AttributeError):
            return []
        return [str(p).strip().lower() for p in lista if str(p).strip()][: self.top_k]

    def predict(self, text: str, explain: bool = True) -> ClassificationResult:
        p_hate = round(self._p_odio(text), 6)
        if not explain:
            return ClassificationResult(p_hate=p_hate)
        marcadas: list[str] = []
        if p_hate >= 0.5:
            try:
                marcadas = self._palabras_ofensivas(text)
            except ClassifierUnavailable as exc:  # la clasificación ya está; sin explicación
                logger.warning("Explicación de Ollama falló: %s", exc)
        items = palabras(text, [], [])
        pesos = [1.0 if p["palabra"].lower() in marcadas else 0.0 for p in items]
        if any(pesos):
            for item, s in zip(items, normalizar(pesos), strict=True):
                item["saliencia"] = round(s, 6)
        return ClassificationResult(
            p_hate=p_hate,
            explanation=top_palabras(items, self.top_k),
            explanation_method="ollama_palabras_modelo",
        )
