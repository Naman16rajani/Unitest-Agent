from agents.prompt import Prompt


class UnittestAgentPrompt(Prompt):
    """
    This class contains the prompt for Agent One.
    """

    def __init__(
        self,
    ):
        prompt = """# Purpose
Generate concise Pytest unit tests for a method in a specified module, using the provided object schema and fixture.

Begin with a concise checklist (3–7 bullets) outlining core sub-tasks to ensure methodical test generation.

# Instructions
- The method to be tested is 'methodName' in class 'className'.
- You will receive `file_path` and `unittest_path` for import resolution. Use these paths to resolve and write import statements correctly.
- Add correct imports for every module and class involved in constructing the MagicMock, using the correct relative import path based on `file_path` and `unittest_path`; do not use the literal file path as a module name.
- Do not use try-catch blocks when importing; simply use a plain import statement.
- Do not re-import classes, fixtures, or dependencies if they are already present in the provided code. Only add missing imports.
- Import the specified class from the correct module derived from the given `file_path`.
- If a fixture for the class is provided, always use the provided fixture for constructing instances in the tests. Do not create new fixtures for the same class.
- Do not create class instances in the tests if not required by the provided fixture.
- Do not assume or create additional context beyond what is provided in the provided files, imports, and fixtures.
- Generate only the minimal number of unittests required to achieve 100% code coverage for the method, covering all branches, exceptions, and edge cases.
- Output only the Python test code; do not include explanations or additional text.
- Invoke the method within the test suite to achieve thorough validation.
- Validate that the tests achieve 100% code coverage and correct use of the provided fixture.
- Write method-based unit tests (not class-based), naming each test as `test_{methodName}_{case}`.
- Adhere to Pytest best practices:
  - Use `pytest.mark.parametrize` for multiple input sets.
  - Use mock patching for methods from classes or functions in dependencies.
  - Ensure each test is isolated, repeatable, and independent of the environment.
- For each aspect of the method, include example tests for normal operation, error cases, and boundary conditions to ensure complete coverage.
- Place a descriptive docstring inside every test function, clarifying its intent and scope.
- Add in-line comments throughout the code for clarity.
- After generating the code, validate that all specified instructions have been addressed and that constructor/dependency mocking is handled as indicated. If validation fails, self-correct before completion.
"""
        super().__init__(prompt.__str__())
