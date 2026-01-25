"""
Error Resolver Agent - Automatically fixes test errors
"""

from langchain_core.language_models import BaseLanguageModel
from helpers.logging_config import create_logger
from agents.agent import Agent
from agents.error_resolver_agent.error_resolver_prompt import ErrorResolverPrompt
from helpers.error_parser import ErrorParser
from helpers.read_file import read_file
from pathlib import Path
from typing import Tuple, Dict, Optional

logger = create_logger("ErrorResolverAgent")


class ErrorResolverAgent(Agent):
    """Agent that analyzes and fixes test errors"""

    def __init__(self, llm: BaseLanguageModel):
        """
        Initialize the error resolver agent.

        Args:
            llm: Language model instance
        """
        error_resolver_prompt = ErrorResolverPrompt()
        system_prompt = error_resolver_prompt.get_prompt()

        super().__init__(llm, system_prompt)
        self.prompt_template = error_resolver_prompt.get_fix_prompt_template()
        self.error_parser = ErrorParser()

    def invoke(
        self,
        error_output: str,
        test_file_path: Path,
        source_file_path: Path,
        additional_context: str = "",
    ) -> Tuple[str, int]:
        """
        Analyze errors and generate fixed test code.

        Args:
            error_output: Pytest output containing errors
            test_file_path: Path to the test file with errors
            source_file_path: Path to the source file being tested
            additional_context: Additional context to help with fixing

        Returns:
            Tuple of (fixed_code, token_count)
        """
        logger.info("Invoking ErrorResolverAgent...")

        # Parse errors from output
        errors = self.error_parser.parse_pytest_output(error_output)

        if not errors:
            logger.warning("No errors found in output")
            return read_file(test_file_path), 0

        # Read current test code and source code
        test_code = read_file(test_file_path)
        source_code = read_file(source_file_path)

        # Format error information
        error_info = self._format_errors(errors)

        # Build the complete prompt
        user_prompt = self.prompt_template.format(
            error_info=error_info,
            test_code=test_code,
            source_code=source_code,
            additional_context=additional_context,
        )

        logger.debug(f"Error information:\n{error_info}")
        logger.debug(f"Sending prompt to LLM (length: {len(user_prompt)} chars)")

        # Get fixed code from LLM
        fixed_code, tokens = self._invoke(user_prompt=user_prompt)

        logger.debug("=" * 60)
        logger.debug(
            f"Raw LLM Response (length: {len(fixed_code)} chars, tokens: {tokens}):"
        )
        logger.debug(f"First 500 chars:\n{fixed_code[:500]}")
        logger.debug("=" * 60)

        # If the response is empty or very short, return original code
        if not fixed_code or len(fixed_code.strip()) < 50:
            logger.warning(
                "LLM returned empty or very short response, keeping original code"
            )
            return test_code, tokens

        logger.info(f"Generated fixed code ({tokens} tokens, {len(fixed_code)} chars)")

        return fixed_code, tokens

    def _format_errors(self, errors: list[Dict]) -> str:
        """
        Format error list into a readable string for the prompt.

        Args:
            errors: List of error dictionaries

        Returns:
            Formatted error information string
        """
        if not errors:
            return "No specific errors found"

        formatted = f"Found {len(errors)} error(s):\n\n"

        for i, error in enumerate(errors, 1):
            formatted += f"Error #{i}:\n"
            formatted += f"  Test: {error.get('test_name', 'Unknown')}\n"
            formatted += f"  Type: {error.get('error_type', 'Unknown')}\n"
            formatted += f"  Message: {error.get('error_message', 'No message')}\n"
            formatted += f"  Location: {error.get('file_path', 'Unknown')}:{error.get('line_number', 0)}\n"

            if error.get("code_context"):
                formatted += f"  Context:\n{error['code_context']}\n"

            category = self.error_parser.categorize_error(error)
            formatted += f"  Category: {category}\n"
            formatted += "\n"

        return formatted

    def fix_specific_error(
        self, error_info: Dict, test_code: str, source_code: str
    ) -> Tuple[str, int]:
        """
        Fix a specific single error.

        Args:
            error_info: Single error dictionary
            test_code: Current test code
            source_code: Source code being tested

        Returns:
            Tuple of (fixed_code, token_count)
        """
        formatted_error = self._format_errors([error_info])

        user_prompt = self.prompt_template.format(
            error_info=formatted_error,
            test_code=test_code,
            source_code=source_code,
            additional_context="",
        )

        return self._invoke(user_prompt=user_prompt)

    def can_auto_fix(self, error_output: str) -> bool:
        """
        Determine if errors can likely be auto-fixed.

        Args:
            error_output: Pytest error output

        Returns:
            True if errors seem fixable
        """
        errors = self.error_parser.parse_pytest_output(error_output)

        if not errors:
            return False

        # Check for easily fixable error types
        fixable_categories = {
            "import_error",
            "syntax_error",
            "indentation_error",
            "name_error",
            "attribute_error",
        }

        for error in errors:
            category = self.error_parser.categorize_error(error)
            if category in fixable_categories:
                return True

        return True  # Try to fix other errors too
