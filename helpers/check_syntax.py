import ast


def check_syntax(code: str) -> list:
    """
    Checks if the syntax of the provided Python code string is valid.

    Args:
        code (str): The Python code to check.

    Returns:
        list: List of syntax errors, empty if valid.
    """
    try:
        ast.parse(code)
        return []
    except SyntaxError as e:
        return [str(e)]
