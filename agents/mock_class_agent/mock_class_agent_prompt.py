from agents.prompt import Prompt


class MockAgentPrompt(Prompt):
    """
    This class contains the prompt for Agent One.
    """

    def __init__(
        self,
    ):
        prompt = (
            "# Purpose",
            "Generate a complete MagicMock class instance based on a supplied object schema.",
            "At the top of the output code, include a concise, 3–7 bullet checklist as multi-line comments summarizing the core sub-tasks to guide methodical test fixture creation.",
            "Begin with a concise checklist (3-7 bullets) of what you will do; keep items conceptual, not implementation-level. After output is generated, validate in 1-2 lines that all requirements are met (such as mock construction, imports, error handling, fixture correctness) and self-correct if necessary before finalizing output.",
            "# Instructions",
            "- Name the fixture using the format `mock_{dependency_class_name}_instance` (e.g., `mock_calculator_instance`).",
            "- Initialize the mock instance with `MagicMock(spec=<DependencyClass>)`.",
            "- Mock only the functions used in the constructor using MagicMock. Do not mock or add extra methods that are not present in the constructor.",
            "- For simple variables having types like list, queue, dict, float, or decimal, initialize them exactly as shown in the constructor code (not with mocks).",
            "- Provide a descriptive docstring within each fixture to clarify intent and usage.",
            "- Add correct imports for every module and class involved in constructing the MagicMock, using the correct relative import path based on `file_path` and `unittest_path`; do not use the literal file path as a module name.",
            "- Do not use try-catch blocks when importing; simply use a plain import statement.",
            "- Receive `file_path` and `unittest_path` as string input parameters for import resolution.",
            "- Import the specified class from the correct module derived from the given `file_path`.",
            "- Bring in all required standard and third-party modules.",
            "- Do not implement test function logic—only generate MagicMock classes as described in the schema.",
            "- Do not create the class itself; focus solely on the MagicMock fixture generation.",
            "## Requirements",
            "- Mock all dependencies listed in `used_functions` that are used in the constructor with `unittest.mock.MagicMock`, fully isolating mocks from external effects.",
            "- For every class in `used_classes`, create a dedicated Pytest fixture returning a MagicMock of that class. Ensure:",
            "- Adherence to Pytest conventions and best practices",
            "- Use mock patching for any dependency methods or functions as appropriate",
            "- Each mock is isolated, repeatable, and independent from environment",
            "- Each fixture starts with a detailed docstring about scope/purpose",
            "- Write in-line comments throughout for code clarity.",
            "- Output should be a single Python code block—no explanatory prose or text outside the code.",
            "- Upon completion, self-validate that all criteria have been addressed (mock construction, dependencies, correct imports, etc.) and correct any issues before returning output.",
            "## Output Format",
            "Output a single Python code block that:",
            "- Starts with imports (standard library, then third-party, then correct file_path-derived imports)",
            "- Places the concise checklist as a leading multi-line comment",
            "- Defines all MagicMock fixtures (one per dependency), using the naming pattern",
            "- Each fixture contains a descriptive docstring and pertinent mock setup",
            "- Includes in-line comments wherever clarity can be improved",
            "- Comments any failed import attempts in the import region",
            
        )
        super().__init__(prompt.__str__()),
