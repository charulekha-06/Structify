import json
from typing import Type, TypeVar
from pydantic import BaseModel
from openai import OpenAI
from app.config import settings
from app.core.logging_config import logger
from app.core.exceptions import AIExtractionException

T = TypeVar("T", bound=BaseModel)

class OpenAIService:
    """Service to handle AI interaction and schema-based structured text extraction."""

    def __init__(self):
        # Instantiate OpenAI client with API Key from settings
        # In a real environment, we'd validate settings.OPENAI_API_KEY is not dummy before calling
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def extract_structured_data(self, text: str, schema: Type[T]) -> T:
        """
        Sends the parsed document text to OpenAI and requests structured output matching the schema.
        
        Args:
            text: Raw or formatted text from the document.
            schema: A subclass of Pydantic BaseModel to parse the text into.
            
        Returns:
            An instance of the schema filled with extracted data.
        """
        try:
            logger.info(f"Sending extraction request to OpenAI using model: {self.model}")
            
            # Use OpenAI's native beta parsing for structured output compliance
            completion = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert document extraction assistant. "
                            "Extract all required details from the provided document text. "
                            "If a detail is not present in the document, leave it as null or default values. "
                            "Do not hallucinate any information."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Here is the document content:\n\n{text}"
                    }
                ],
                response_format=schema,
            )
            
            # The structured parser guarantees the output adheres to the schema
            parsed_data = completion.choices[0].message.parsed
            
            if parsed_data is None:
                # Fallback if parsed content is null (which can happen under refusal or filtering)
                refusal = completion.choices[0].message.refusal
                logger.error(f"OpenAI refused or failed to parse: {refusal}")
                raise AIExtractionException(f"OpenAI parsing refused or returned empty. Refusal: {refusal}")
            
            logger.info("Successfully received structured output from OpenAI")
            return parsed_data
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {str(e)}", exc_info=True)
            raise AIExtractionException(str(e))
