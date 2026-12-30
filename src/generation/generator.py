from abc import ABC, abstractmethod
from typing import List, Optional
import torch
from loguru import logger

from src.utils.config import config
from src.vectorstore.store import VectorRecord
from src.retrieval.retriever import RetrievalResult
from src.dialogue.dialogue_manager import DialogueContext, format_dialogue_guidance


def assemble_labeled_context(chunks: List[RetrievalResult], max_domain: int = 5, max_personal: int = 3) -> str:
    """Format retrieved items into strictly separated domain evidence and personal context blocks."""
    domain_parts = []
    personal_parts = []

    for chunk in chunks:
        meta = chunk.chunk.metadata or {}
        scope = meta.get("context_scope")
        if scope is None:
            data_type = meta.get("data_type", "")
            scope = (
                "personal"
                if data_type in ("user_private", "clinician_private") or meta.get("source") == "pkb_fact"
                else "domain"
            )

        if scope == "personal":
            if len(personal_parts) >= max_personal:
                continue
            item_type = meta.get("memory_type") or meta.get("entity_type") or meta.get("source_type") or "note"
            source = meta.get("source", "pkb")
            item_id = meta.get("memory_key") or meta.get("fact_id") or chunk.chunk.chunk_id
            conf = meta.get("confidence")
            conf_str = f" | confidence: {conf}" if conf is not None else ""
            inferred_flag = meta.get("is_inferred")
            label_tag = ""
            if inferred_flag is True:
                label_tag = " | Inferred"
            elif inferred_flag is False:
                label_tag = " | Fact"
            personal_parts.append(
                f"[Personal {len(personal_parts) + 1}{label_tag} | type: {item_type} | source: {source} | id: {item_id}{conf_str}]\n"
                f"{chunk.chunk.text}"
            )
        else:
            if len(domain_parts) >= max_domain:
                continue
            source = meta.get("source", "Unknown")
            domain_parts.append(
                f"[Domain {len(domain_parts) + 1} | source: {source} | chunk: {chunk.chunk.chunk_id}]\n"
                f"{chunk.chunk.text}"
            )

    domain_block = "\n\n".join(domain_parts) if domain_parts else "No relevant domain evidence found."
    personal_block = "\n\n".join(personal_parts) if personal_parts else "None relevant to this query."

    return f"[DOMAIN EVIDENCE]\n{domain_block}\n\n[PERSONAL CONTEXT]\n{personal_block}"


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass

    @abstractmethod
    def generate_with_context(self, query: str, context_chunks: List[RetrievalResult], role: str, **kwargs) -> str:
        pass


class LocalLLMGenerator(BaseGenerator):
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        max_length: int = None,
        temperature: float = None,
        top_p: float = None,
    ):
        self.model_name = model_name or config.get("models.generator.name", "microsoft/phi-2")
        self.device = device or config.get("models.generator.device", "cpu")
        self.max_length = max_length or config.get("models.generator.max_length", 2048)
        self.temperature = temperature or config.get("models.generator.temperature", 0.7)
        self.top_p = top_p or config.get("models.generator.top_p", 0.9)
        self._model = None
        self._tokenizer = None
        self._load_model()

    def _load_model(self):
        logger.info(f"Loading generator model: {self.model_name}")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self._model.eval()
        logger.info("Generator model loaded successfully")

    def generate(self, prompt: str, **kwargs) -> str:
        max_new_tokens = kwargs.get("max_new_tokens", 512)
        temperature = kwargs.get("temperature", self.temperature)
        top_p = kwargs.get("top_p", self.top_p)

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_length - max_new_tokens).to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        generated = self._tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return generated.strip()

    def generate_with_context(self, query: str, context_chunks: List[RetrievalResult], role: str, **kwargs) -> str:
        context = self._assemble_context(context_chunks)
        dialogue_context = kwargs.get("dialogue_context")
        prompt = self._build_prompt(query, context, role, dialogue_context=dialogue_context)
        return self.generate(prompt, **kwargs)

    def _assemble_context(self, chunks: List[RetrievalResult]) -> str:
        return assemble_labeled_context(chunks)

    def _get_parent_chunk(self, chunk: VectorRecord, parent_id: str) -> Optional[VectorRecord]:
        if parent_id in chunk.metadata.get("parent_text", ""):
            return chunk
        return None

    def _build_prompt(
        self,
        query: str,
        context: str,
        role: str,
        dialogue_context: Optional[DialogueContext] = None,
    ) -> str:
        guidance = format_dialogue_guidance(dialogue_context)
        if role == "patient":
            return self._build_patient_prompt(query, context, guidance)
        elif role == "clinician":
            return self._build_clinician_prompt(query, context, guidance)
        else:
            return self._build_default_prompt(query, context, guidance)

    def _build_patient_prompt(self, query: str, context: str, guidance: str = "") -> str:
        guidance_block = f"\n{guidance}\n" if guidance else ""
        return f"""
You are a retrieval-augmented AI mental health support assistant.

Use [DOMAIN EVIDENCE] for factual/educational guidance.
Use [PERSONAL CONTEXT] only to tailor tone and relevance to this user.
Never present [PERSONAL CONTEXT] as clinical evidence or a diagnosis.
Never pretend to be human, never claim to know how the user feels, and never encourage emotional dependence.
If the answer is not supported by the supplied evidence, say "The provided context does not contain enough information."
Keep the answer concise.
{guidance_block}
--------------------
{context}
--------------------

Question:
{query}

Answer:
"""

    def _build_clinician_prompt(self, query: str, context: str, guidance: str = "") -> str:
        guidance_block = f"\n{guidance}\n" if guidance else ""
        return f"""You are an AI clinical decision support assistant for mental health professionals. Provide structured, evidence-based information.

GUIDELINES:
- Use precise clinical terminology
- Base clinical claims on [DOMAIN EVIDENCE] and cite sources
- Treat [PERSONAL CONTEXT] strictly as clinician-private notes/context, not generalized evidence
- Note limitations and when to refer to specialists
{guidance_block}
{context}

Clinical Query: {query}

Structured Response:"""

    def _build_default_prompt(self, query: str, context: str, guidance: str = "") -> str:
        guidance_block = f"\n{guidance}\n\n" if guidance else ""
        return f"""{guidance_block}Context: {context}

Question: {query}

Answer:"""


class MockGenerator(BaseGenerator):
    def __init__(self):
        self.last_prompt = ""

    def generate(self, prompt: str, **kwargs) -> str:
        self.last_prompt = prompt
        return f"[MOCK RESPONSE] Generated response for: {prompt[:100]}..."

    def generate_with_context(self, query: str, context_chunks: List[RetrievalResult], role: str, **kwargs) -> str:
        context = assemble_labeled_context(context_chunks)
        dialogue_context = kwargs.get("dialogue_context")
        guidance = format_dialogue_guidance(dialogue_context)
        guidance_block = f"{guidance}\n\n" if guidance else ""
        self.last_prompt = f"{guidance_block}{context}\n\nQuery: {query}"
        context_summary = "\n".join([f"- {c.chunk.text[:100]}..." for c in context_chunks[:3]])
        return f"[MOCK {role.upper()} RESPONSE]\nQuery: {query}\nContext used:\n{context_summary}\n\nThis is a mock response. Replace with actual LLM for production."


import requests

class OllamaGenerator(BaseGenerator):
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.last_prompt = ""

    def generate(self, prompt: str, **kwargs) -> str:
        max_new_tokens = kwargs.get("max_new_tokens", 256)
        temperature = kwargs.get("temperature", 0)
        top_p = kwargs.get("top_p", 0.9)

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options":{
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_new_tokens,
                }
            }
        )

        self.last_prompt = prompt
        

        if response.status_code != 200:
            logger.error(f"Ollama error: HTTP {response.status_code}")
            return "Error generating response"

        answer = response.json()["response"].strip()
        return answer

    def generate_with_context(self, query: str, context_chunks: List[RetrievalResult], role: str, **kwargs) -> str:
        context = self._assemble_context(context_chunks)
        dialogue_context = kwargs.get("dialogue_context")
        prompt = self._build_prompt(query, context, role, dialogue_context=dialogue_context)
        return self.generate(prompt)

    def _assemble_context(self, chunks: List[RetrievalResult]) -> str:
        return assemble_labeled_context(chunks)

    def _build_prompt(
        self,
        query: str,
        context: str,
        role: str,
        dialogue_context: Optional[DialogueContext] = None,
    ) -> str:
        guidance = format_dialogue_guidance(dialogue_context)
        guidance_block = f"\n{guidance}\n" if guidance else ""
        if role == "patient":
            return f"""You are a retrieval-augmented AI mental health support assistant.

Base factual guidance on [DOMAIN EVIDENCE].
Use [PERSONAL CONTEXT] only to personalize relevance and tone; never treat personal context as clinical evidence or a diagnosis.
Never pretend to be human, never claim to know how the user feels, and never encourage emotional dependence.
Do not use outside knowledge.
{guidance_block}
{context}

User Query:
{query}

Answer:"""

        elif role == "clinician":
            return f"""You are an AI clinical decision support assistant.

Base clinical claims on [DOMAIN EVIDENCE].
Treat [PERSONAL CONTEXT] strictly as clinician-private context, not generalized evidence.
{guidance_block}
{context}

Clinical Query:
{query}

Answer:"""

        else:
            return f"""{guidance_block}{context}

Query:
{query}

Answer:"""

def get_generator(generator_type: str = "ollama") -> BaseGenerator:
    if generator_type == "local":
        return LocalLLMGenerator()
    elif generator_type == "ollama":
        return OllamaGenerator()
    elif generator_type == "mock":
        return MockGenerator()
    else:
        raise ValueError(f"Unknown generator type: {generator_type}")