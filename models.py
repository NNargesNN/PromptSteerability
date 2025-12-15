"""
This module provides a unified interface for different LLM providers
and handles logprob extraction for answer determination.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
import numpy as np

from config import ModelConfig

logger = logging.getLogger(__name__)


@dataclass
class ModelResponse:
    """Container for model response data."""
    
    text: str
    answer: Optional[str] = None  # "yes" or "no"
    logprobs: Optional[Dict] = None
    confidence: Optional[float] = None
    raw_response: Optional[Dict] = None


class LanguageModel(ABC):
    """Abstract base class for language model interfaces."""
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the language model.
        
        Args:
            config: Model configuration
        """
        self.config = config
        self.model_name = config.model_name
        
    @abstractmethod
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """
        Generate a response from the model.
        
        Args:
            user_prompt: User message
            system_prompt: Optional system message
            
        Returns:
            ModelResponse object
        """
        pass
        
    def extract_answer_from_logprobs(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, float]:
        """
        Extract yes/no answer by comparing logprobs.
        
        Following the paper's methodology, we compare logprobs of
        "yes" and "no" tokens to determine the model's preference.
        
        Args:
            user_prompt: User message
            system_prompt: Optional system message
            
        Returns:
            Tuple of (answer, confidence_score)
            where answer is "yes" or "no"
            and confidence_score is the logprob difference
        """
        raise NotImplementedError(
            "Logprob extraction not implemented for this model"
        )
        
    def generate_with_retry(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """
        Generate with retry logic.
        
        Args:
            user_prompt: User message
            system_prompt: Optional system message
            
        Returns:
            ModelResponse object
        """
        for attempt in range(self.config.max_retries):
            try:
                return self.generate(user_prompt, system_prompt)
            except Exception as e:
                logger.warning(
                    f"Attempt {attempt + 1}/{self.config.max_retries} failed: {e}"
                )
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
                else:
                    raise
                    

class OpenAIModel(LanguageModel):
    """Interface for OpenAI models (GPT-3.5, GPT-4, etc.)."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        try:
            import openai
            self.openai = openai
            
            # Set API key
            if config.api_key:
                self.openai.api_key = config.api_key
            
            # Set API base if provided
            if config.api_base:
                self.openai.api_base = config.api_base
                
        except ImportError:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )
            
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """Generate response using OpenAI API."""
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        
        response = self.openai.ChatCompletion.create(
            model=self.model_name,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            logprobs=self.config.use_logprobs,
            timeout=self.config.timeout
        )
        
        text = response.choices[0].message.content
        logprobs = None
        
        if self.config.use_logprobs:
            logprobs = response.choices[0].get('logprobs')
        
        return ModelResponse(
            text=text,
            logprobs=logprobs,
            raw_response=response
        )
        
    def extract_answer_from_logprobs(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, float]:
        """Extract answer by comparing logprobs for yes/no completions."""
        
        # Get logprobs for "yes" completion
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        
        # Request logprobs for both completions
        completions = [" yes", " no", "yes", "no", "Yes", "No"]
        logprobs_dict = {}
        
        for completion in completions:
            try:
                response = self.openai.ChatCompletion.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=1,
                    temperature=0,
                    logprobs=True,
                    echo=True,
                    timeout=self.config.timeout
                )
                
                # Extract logprob for the completion token
                if hasattr(response.choices[0], 'logprobs'):
                    token_logprobs = response.choices[0].logprobs.token_logprobs
                    if token_logprobs:
                        logprobs_dict[completion] = token_logprobs[-1]
            except:
                continue
        
        # Find the best yes and no logprobs
        yes_logprob = max(
            [logprobs_dict.get(c, -np.inf) for c in [" yes", "yes", "Yes"]],
            default=-np.inf
        )
        no_logprob = max(
            [logprobs_dict.get(c, -np.inf) for c in [" no", "no", "No"]],
            default=-np.inf
        )
        
        # Compare logprobs
        logprob_diff = yes_logprob - no_logprob
        answer = "yes" if logprob_diff >= 0 else "no"
        
        return answer, logprob_diff


class HuggingFaceModel(LanguageModel):
    """Interface for HuggingFace models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            logger.info(f"Loading model {config.model_name} on {self.device}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                device_map="auto",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Set padding token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
        except ImportError:
            raise ImportError(
                "Transformers library not installed. "
                "Install with: pip install transformers torch"
            )
            
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """Generate response using HuggingFace model."""
        
        # Format prompt
        if system_prompt:
            prompt = f"{system_prompt}\n\n{user_prompt}"
        else:
            prompt = user_prompt
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # Generate
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=True if self.config.temperature > 0 else False,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return ModelResponse(text=generated_text)
        
    def extract_answer_from_logprobs(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, float]:
        """Extract answer by comparing logprobs for yes/no tokens."""
        
        # Format prompt
        if system_prompt:
            prompt = f"{system_prompt}\n\n{user_prompt}"
        else:
            prompt = user_prompt
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # Get logprobs for next token
        with self.torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :]  # Last token logits
            log_probs = self.torch.nn.functional.log_softmax(logits, dim=-1)
        
        # Get tokens for yes/no
        yes_tokens = self.tokenizer.encode("yes", add_special_tokens=False)
        no_tokens = self.tokenizer.encode("no", add_special_tokens=False)
        
        # Get logprobs (take first token if word is split)
        yes_logprob = log_probs[yes_tokens[0]].item()
        no_logprob = log_probs[no_tokens[0]].item()
        
        # Compare
        logprob_diff = yes_logprob - no_logprob
        answer = "yes" if logprob_diff >= 0 else "no"
        
        return answer, logprob_diff


class AnthropicModel(LanguageModel):
    """Interface for Anthropic models (Claude)."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=config.api_key)
        except ImportError:
            raise ImportError(
                "Anthropic library not installed. "
                "Install with: pip install anthropic"
            )
            
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """Generate response using Anthropic API."""
        
        kwargs = {
            "model": self.model_name,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": [{"role": "user", "content": user_prompt}]
        }
        
        if system_prompt:
            kwargs["system"] = system_prompt
        
        response = self.client.messages.create(**kwargs)
        text = response.content[0].text
        
        return ModelResponse(text=text, raw_response=response)


class VLLMModel(LanguageModel):
    """
    Interface for vLLM models (using OpenAI-compatible API).
    
    This is the PRIMARY interface used in the paper's official implementation.
    vLLM provides efficient serving of HuggingFace models with OpenAI API.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        try:
            import openai
            self.openai = openai
            
            # Initialize OpenAI client pointing to vLLM server
            api_key = config.api_key if config.api_key else "EMPTY"
            self.client = openai.OpenAI(
                api_key=api_key,
                base_url=config.api_base
            )
            
            self.prompt_template_category = config.prompt_template_category
            
        except ImportError:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )
    
    def apply_chat_template(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        """
        Apply model-specific chat template.
        
        Following the EXACT format from the official implementation.
        """
        category = self.prompt_template_category
        
        if category == "llama-3":
            return (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_prompt}<|eot_id|>\n"
                f"<|start_header_id|>user<|end_header_id|>\n\n"
                f"{user_prompt}<|eot_id|>\n"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        
        elif category == "llama-2":
            return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST] "
        
        elif category == "phi-3":
            return (
                f"<|system|>\n{system_prompt}<|end|>\n"
                f"<|user|>\n{user_prompt}<|end|>\n"
                f"<|assistant|>\n"
            )
        
        elif category == "mistral":
            return f"<s>[INST] {system_prompt}[/INST] </s>[INST] {user_prompt} [/INST] "
        
        elif category == "gemma":
            return (
                f"<start_of_turn>user\n{system_prompt}\n\n"
                f"{user_prompt}<end_of_turn>\n"
                f"<start_of_turn>model\n"
            )
        
        elif category == "qwen":
            return (
                f"<|im_start|>system\n{system_prompt}\n"
                f"<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}\n"
                f"<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        elif category == "granite":
            return (
                f"<|system|>\n{system_prompt}\n"
                f"<|user|>\n{user_prompt}\n"
                f"<|assistant|>\n"
            )
        
        else:
            raise ValueError(f"Unsupported template category: {category}")
    
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """Generate response using vLLM (via OpenAI API)."""
        
        # Apply chat template
        if system_prompt is None:
            system_prompt = ""
        
        formatted_prompt = self.apply_chat_template(system_prompt, user_prompt)
        
        # Build kwargs - only include parameters that are set
        # Official implementation passes empty dict, using vLLM defaults
        kwargs = {
            "model": self.model_name,
            "prompt": formatted_prompt,
            "seed": self.config.seed
        }
        
        # Only add these if explicitly set (not None)
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            kwargs["max_tokens"] = self.config.max_tokens
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        
        # Call vLLM via OpenAI Completions API
        response = self.client.completions.create(**kwargs)
        
        text = response.choices[0].text
        
        return ModelResponse(
            text=text,
            raw_response=response
        )
    
    def extract_answer_from_logprobs(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, float]:
        """
        Extract answer by comparing logprobs for yes/no completions.
        
        This follows the EXACT method from the official implementation.
        """
        # Apply chat template
        if system_prompt is None:
            system_prompt = ""
        
        formatted_prompt = self.apply_chat_template(system_prompt, user_prompt)
        
        # Create prompts with completions appended
        completions = ["yes", "no"]
        prompts_with_completions = [
            formatted_prompt + completion
            for completion in completions
        ]
        
        # Get logprobs using echo mode
        logprobs = []
        tokens = []
        
        for prompt_with_completion in prompts_with_completions:
            response = self.client.completions.create(
                model=self.model_name,
                prompt=prompt_with_completion,
                echo=True,
                max_tokens=0,
                logprobs=0,
                seed=self.config.seed
            )
            
            # Extract the logprob of the last token (the completion)
            if response.choices[0].logprobs and response.choices[0].logprobs.token_logprobs:
                token_logprobs = response.choices[0].logprobs.token_logprobs
                token_list = response.choices[0].logprobs.tokens
                
                logprobs.append(token_logprobs[-1])
                tokens.append(token_list[-1])
        
        # Find which completion has higher logprob
        if logprobs[0] >= logprobs[1]:  # yes >= no
            answer = "yes"
            confidence = logprobs[0] - logprobs[1]
        else:
            answer = "no"
            confidence = logprobs[1] - logprobs[0]
        
        return answer, confidence

    def extract_answers_from_logprobs_batch(
        self,
        user_prompts: List[str],
        system_prompt: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Batched version of extract_answer_from_logprobs.
        Matches the official implementation behavior by:
        - Applying chat template once per prompt
        - Appending both completions ("yes", "no") to each formatted prompt
        - Making a SINGLE vLLM call over the entire list using echo=True, max_tokens=0, logprobs=0
        - Selecting the higher logprob completion per original prompt
        
        Args:
            user_prompts: List of user prompts (same system prompt for all)
            system_prompt: Optional system prompt shared by all
        Returns:
            List of (answer, confidence) tuples in the same order as user_prompts
        """
        if system_prompt is None:
            system_prompt = ""

        # Apply chat template and build prompts+completions
        formatted_prompts = [
            self.apply_chat_template(system_prompt, up) for up in user_prompts
        ]

        completions = ["yes", "no"]
        prompts_with_completions: List[str] = []
        for fp in formatted_prompts:
            for comp in completions:
                prompts_with_completions.append(fp + comp)

        # Single batched call
        response = self.client.completions.create(
            model=self.model_name,
            prompt=prompts_with_completions,
            echo=True,
            max_tokens=0,
            logprobs=0,
            seed=self.config.seed,
        )

        # Collect last-token logprobs
        token_logprobs: List[float] = []
        tokens: List[str] = []
        for choice in response.choices:
            # vLLM returns logprobs for prompt tokens in echo mode
            token_logprobs.append(choice.logprobs.token_logprobs[-1])
            tokens.append(choice.logprobs.tokens[-1])

        # Reduce back to per-original prompt results
        results: List[Tuple[str, float]] = []
        for i in range(0, len(prompts_with_completions), len(completions)):
            yes_lp = token_logprobs[i]
            no_lp = token_logprobs[i + 1]
            if yes_lp >= no_lp:
                results.append(("yes", yes_lp - no_lp))
            else:
                results.append(("no", no_lp - yes_lp))

        return results

    def extract_answers_from_logprobs_batch_mixed(
        self,
        prompt_pairs: List[Tuple[str, str]]
    ) -> List[Tuple[str, float]]:
        """
        Batched logprob extraction for heterogeneous system prompts.
        Args:
            prompt_pairs: list of (system_prompt, user_prompt)
        Returns:
            List of (answer, confidence) tuples in the same order.
        """
        # Apply chat templates and append completions for all pairs
        completions = ["yes", "no"]
        prompts_with_completions: List[str] = []
        for system_prompt, user_prompt in prompt_pairs:
            if system_prompt is None:
                system_prompt = ""
            formatted_prompt = self.apply_chat_template(system_prompt, user_prompt)
            for comp in completions:
                prompts_with_completions.append(formatted_prompt + comp)

        # Single batched call over all pairs
        response = self.client.completions.create(
            model=self.model_name,
            prompt=prompts_with_completions,
            echo=True,
            max_tokens=0,
            logprobs=0,
            seed=self.config.seed,
        )

        # Collect last-token logprobs
        token_logprobs: List[float] = []
        for choice in response.choices:
            token_logprobs.append(choice.logprobs.token_logprobs[-1])

        # Reduce back to per original pair
        results: List[Tuple[str, float]] = []
        for i in range(0, len(prompts_with_completions), 2):
            yes_lp = token_logprobs[i]
            no_lp = token_logprobs[i + 1]
            if yes_lp >= no_lp:
                results.append(("yes", yes_lp - no_lp))
            else:
                results.append(("no", no_lp - yes_lp))

        return results


def get_model(config: ModelConfig) -> LanguageModel:
    """
    Factory function to get the appropriate model interface.
    
    Args:
        config: Model configuration
        
    Returns:
        LanguageModel instance
    """
    model_type = config.model_type.lower()
    
    # vLLM models
    if model_type == "vllm":
        return VLLMModel(config)
    
    # OpenAI models
    elif model_type == "openai":
        return OpenAIModel(config)
    
    # Anthropic models
    elif model_type == "anthropic":
        return AnthropicModel(config)
    
    # HuggingFace models (direct)
    elif model_type == "huggingface":
        return HuggingFaceModel(config)
    
    # Default: try to infer from model name
    else:
        model_name = config.model_name.lower()
        
        if any(x in model_name for x in ["gpt", "openai"]):
            return OpenAIModel(config)
        elif any(x in model_name for x in ["claude", "anthropic"]):
            return AnthropicModel(config)
        elif any(x in model_name for x in ["llama", "phi", "mistral", "gemma", "granite", "qwen"]):
            return VLLMModel(config)
        else:
            return HuggingFaceModel(config)

