import time
from typing import Type, TypeVar
from pydantic import BaseModel
from openai import OpenAI

from app.config import settings
from app.core.logging_config import logger
from app.core.exceptions import AIExtractionException
from app.models.schemas import LLMExtractedOutput

T = TypeVar("T", bound=BaseModel)


class LLMExtractionService:
    """Service to handle structured LLM extractions from text chunks with configurable schemas and auto-retry logic."""

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def extract_from_chunk(
        self, 
        text: str, 
        schema: Type[T], 
        max_retries: int = 3, 
        initial_delay: float = 1.0
    ) -> LLMExtractedOutput[T]:
        """
        Sends chunk text to OpenAI using structured outputs mapped to a generic envelope
        carrying the custom configurable schema. Retries automatically if connection
        errors, rate limits, refusals, or JSON schema mismatches occur.
        
        Args:
            text: Text content of the chunk.
            schema: Configurable Pydantic BaseModel to extract.
            max_retries: Maximum number of request attempts.
            initial_delay: Initial sleep time in seconds for exponential backoff.
            
        Returns:
            An LLMExtractedOutput container parameterised by the schema.
        """
        # Dynamically parameterise the generic LLMExtractedOutput with the provided schema
        target_format = LLMExtractedOutput[schema]
        
        delay = initial_delay
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    f"LLM Extraction attempt {attempt}/{max_retries} for schema '{schema.__name__}'"
                )
                
                logger.info(f"LLM Called: invoking OpenAI chat completions parse. Model: {self.model}, Schema: {schema.__name__}")
                llm_start = time.time()
                
                completion = self.client.beta.chat.completions.parse(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise document extraction system. "
                                "Extract fields matching the target schema from the provided document chunk. "
                                "For any field specified in the target schema that cannot be found or "
                                "extracted from the text, add the field name exactly to the 'missing_fields' list. "
                                "Assign an overall extraction confidence score between 0.0 and 1.0. "
                                "Briefly explain your extraction reasoning."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Document Chunk:\n\n{text}"
                        }
                    ],
                    response_format=target_format
                )
                
                llm_duration = time.time() - llm_start
                logger.info(f"LLM Completed: received completions parse. Execution Time: {round(llm_duration, 3)} seconds.")
                
                parsed_data = completion.choices[0].message.parsed
                
                if parsed_data is not None:
                    logger.info(f"Successful extraction on attempt {attempt}")
                    return parsed_data
                
                # Check for model refusal (e.g. content policy violations or formatting refusals)
                refusal = completion.choices[0].message.refusal
                logger.warning(
                    f"Attempt {attempt} returned null output. Refusal reasons: {refusal}"
                )
                last_error = f"Model refusal: {refusal}"
                
            except Exception as e:
                logger.error(
                    f"Attempt {attempt} failed during LLM extraction: {str(e)}", 
                    exc_info=True
                )
                last_error = str(e)
            
            # If not the last attempt, back off and retry
            if attempt < max_retries:
                logger.info(f"Retrying extraction in {delay}s...")
                time.sleep(delay)
                delay *= 2
                
        # If all attempts fail, raise a custom exception
        raise AIExtractionException(
            f"Failed structured extraction after {max_retries} attempts. Last error: {last_error}"
        )
