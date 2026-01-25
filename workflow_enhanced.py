"""
Enhanced Workflow with Coverage Iteration and Error Resolution
"""

from agents.mock_class_agent.mock_class_agent import MockClassAgent
from agents.error_resolver_agent.error_resolver_agent import ErrorResolverAgent
from helpers.analyzers.class_formatter_analyzer import ClassFormatterAnalyzer
from helpers.logging_config import logger, create_logger
from helpers.coverage_analyzer import CoverageAnalyzer
from helpers.error_parser import ErrorParser
import json
from agents.unittest_agent.unittest_agent import UnitTestAgent
from helpers.analyzers.method_formatter_analyzer import MethodFormatterAnalyzer
from helpers.check_syntax import check_syntax
from helpers.clean_code import clean_code
from helpers.read_file import read_file
from helpers.save_code import save_code
from helpers.test_runner import (
    run_pytest_with_coverage,
    display_coverage_summary,
    display_test_results,
)
from pathlib import Path
from typing import Optional
from config import SystemConfig, get_default_config

logger = create_logger("EnhancedWorkflow")
MAX_AGENT_FLOW_COUNT = 3


from agents.existing_test_analyzer_agent.existing_test_analyzer_agent import (
    ExistingTestAnalyzerAgent,
)


def enhanced_workflow(
    llm_instance,
    file: str,
    save_path: Path,
    folder_structure: str,
    config: Optional[SystemConfig] = None,
) -> int:
    """
    Enhanced workflow with iterative coverage and error resolution.

    Args:
        llm_instance: LLM instance for agents
        file: Source file path to generate tests for
        save_path: Path to save generated tests
        folder_structure: Project folder structure
        config: System configuration (optional)

    Returns:
        Total tokens used
    """
    if config is None:
        config = get_default_config()

    try:
        if not check_syntax(read_file(file)):
            logger.error("Source file has syntax errors")
            return 0

        source_file = Path(file)
        test_file = Path(save_path)
        token_count = 0

        # Initialize all agents
        method_analyzer = MethodFormatterAnalyzer()
        class_analyzer = ClassFormatterAnalyzer()
        unit_test_agent = UnitTestAgent(llm_instance)
        mock_class_agent = MockClassAgent(llm_instance)
        existing_test_analyzer_agent = ExistingTestAnalyzerAgent(llm_instance)
        error_resolver_agent = ErrorResolverAgent(llm_instance)
        coverage_analyzer = CoverageAnalyzer()
        error_parser = ErrorParser()

        # Analyze code structure
        analysis_data = method_analyzer.format_analysis(file)
        class_analysis_data = class_analyzer.format_analysis(file)

        logger.info(
            f"Found {len(analysis_data)} methods and {len(class_analysis_data)} classes"
        )

        # Phase 1: Generate Mock Classes
        print("\n" + "=" * 60)
        print("🎭 Phase 1: Generating Mock Classes...")
        print("=" * 60)

        for classes in class_analysis_data:
            print(f"  Generating mock class for: {classes['class_name']}")
            mock_code, token_inc = mock_class_agent.invoke(
                user_prompt=classes,
                input_folder_path=file,
                output_folder_path=save_path,
                folder_structure=folder_structure,
            )
            token_count += token_inc
            mock_code = clean_code(mock_code)
            save_code(save_path, mock_code)

        # Phase 2: Initial Test Generation
        print("\n" + "=" * 60)
        print("🧪 Phase 2: Generating Initial Unit Tests...")
        print("=" * 60)

        token_count += _generate_tests_for_methods(
            analysis_data,
            save_path,
            folder_structure,
            unit_test_agent,
            existing_test_analyzer_agent,
        )

        print("\n✅ Initial unit tests generated successfully!")

        # Phase 3: Iterative Coverage & Error Resolution
        print("\n" + "=" * 60)
        print("🎯 Phase 3: Iterative Coverage & Error Resolution...")
        print("=" * 60)

        coverage_iteration = 0
        target_coverage = config.testing.coverage_target
        max_iterations = config.testing.max_coverage_iterations
        max_error_attempts = config.testing.max_error_fix_attempts

        while coverage_iteration < max_iterations:
            coverage_iteration += 1
            print(f"\n📊 Coverage Iteration {coverage_iteration}/{max_iterations}")
            print("-" * 60)

            # Run tests with coverage
            success, output, coverage_pct = run_pytest_with_coverage(
                test_file_path=test_file,
                source_file_path=source_file,
                htmlcov_dir="htmlcov",
            )

            # Display results
            display_test_results(output, success)
            display_coverage_summary(output)

            # Extract coverage percentage
            current_coverage = _extract_coverage_number(coverage_pct)

            print(
                f"\n📈 Current Coverage: {current_coverage:.1f}% | Target: {target_coverage:.1f}%"
            )

            # Phase 3a: Handle test errors if any
            if not success:
                print("\n⚠️  Tests failed - attempting error resolution...")

                error_fix_attempt = 0
                while not success and error_fix_attempt < max_error_attempts:
                    error_fix_attempt += 1
                    print(
                        f"  🔧 Error fix attempt {error_fix_attempt}/{max_error_attempts}"
                    )

                    # Get fixed code
                    fixed_code, token_inc = error_resolver_agent.invoke(
                        error_output=output,
                        test_file_path=test_file,
                        source_file_path=source_file,
                        additional_context=f"Coverage iteration {coverage_iteration}",
                    )
                    token_count += token_inc

                    # Log fix details
                    print(f"    Received {len(fixed_code)} chars from error resolver")
                    logger.debug(f"Fixed code preview:\n{fixed_code[:300]}")

                    # Clean and validate fixed code
                    fixed_code_cleaned = clean_code(fixed_code)

                    # Check if we actually got code back
                    if len(fixed_code_cleaned.strip()) < 100:
                        print(
                            f"    ⚠️  LLM returned very short response ({len(fixed_code_cleaned)} chars)"
                        )
                        logger.warning(
                            f"Short response from LLM:\n{fixed_code_cleaned}"
                        )
                        # Try to use raw output if clean code is too short
                        if len(fixed_code.strip()) > len(fixed_code_cleaned.strip()):
                            print("    Using raw response instead of cleaned")
                            fixed_code_cleaned = fixed_code.strip()

                    # Syntax check
                    if not check_syntax(fixed_code_cleaned):
                        print("    ❌ Fixed code has syntax errors, retrying...")
                        logger.debug(
                            f"Syntax error in code:\n{fixed_code_cleaned[:500]}"
                        )
                        continue

                    # Compare with existing code to see if anything changed
                    existing_code = read_file(test_file) if test_file.exists() else ""
                    if fixed_code_cleaned == existing_code:
                        print(
                            "    ⚠️  Fixed code identical to existing code (no changes made)"
                        )
                        logger.warning("Error resolver returned identical code")
                        continue

                    # Save the fixed code
                    print(f"    💾 Saving fixed code ({len(fixed_code_cleaned)} chars)")
                    save_code(save_path, fixed_code_cleaned)

                    # Re-run tests
                    print("    🧪 Re-running tests...")
                    success, output, coverage_pct = run_pytest_with_coverage(
                        test_file_path=test_file,
                        source_file_path=source_file,
                        htmlcov_dir="htmlcov",
                    )

                    if success:
                        print("    ✅ Tests now passing!")
                        current_coverage = _extract_coverage_number(coverage_pct)
                        break
                    else:
                        print(
                            f"    ❌ Tests still failing after fix attempt {error_fix_attempt}"
                        )

                if not success:
                    print("  ❌ Could not resolve all errors automatically")
                    print("  📝 Manual intervention may be required")
                    break

            # Phase 3b: Check coverage target
            if current_coverage >= target_coverage:
                print(
                    f"\n🎉 Target coverage achieved! ({current_coverage:.1f}% >= {target_coverage:.1f}%)"
                )
                break

            # Phase 3c: Identify and test uncovered code
            print(
                f"\n🔍 Coverage gap detected: {target_coverage - current_coverage:.1f}%"
            )
            print("  Analyzing uncovered code...")

            coverage_data = coverage_analyzer.parse_coverage_data(source_file)
            if not coverage_data:
                print("  ⚠️  Could not parse coverage data")
                break

            uncovered_functions = coverage_analyzer.get_uncovered_functions(
                source_file, coverage_data
            )

            if not uncovered_functions:
                print("  ℹ️  No specific uncovered functions identified")
                break

            print(
                f"  Found {len(uncovered_functions)} uncovered or partially covered functions:"
            )
            for func in uncovered_functions[:5]:  # Show first 5
                if func["class_name"]:
                    func_name = f"{func['class_name']}.{func['function_name']}"
                else:
                    func_name = func["function_name"]
                print(f"    - {func_name} ({func['coverage_percent']:.1f}% covered)")

            # Generate tests for uncovered functions
            print("\n  🔨 Generating tests for uncovered code...")

            # Find methods that need testing
            uncovered_methods = _map_uncovered_to_analysis(
                uncovered_functions, analysis_data
            )

            if uncovered_methods:
                token_count += _generate_tests_for_methods(
                    uncovered_methods,
                    save_path,
                    folder_structure,
                    unit_test_agent,
                    existing_test_analyzer_agent,
                    focus_message="uncovered code",
                )
            else:
                print("  ℹ️  Could not map uncovered functions to testable methods")
                break

        # Final summary
        print("\n" + "=" * 60)
        print("📋 FINAL SUMMARY")
        print("=" * 60)
        print(f"✨ Completed in {coverage_iteration} coverage iteration(s)")
        print(f"📊 Final Coverage: {current_coverage:.1f}%")
        print(f"🎯 Target Coverage: {target_coverage:.1f}%")
        print(f"🪙 Total Tokens Used: {token_count}")

        # Show HTML report
        htmlcov_path = Path("htmlcov") / "index.html"
        if htmlcov_path.exists():
            print(f"\n📄 HTML Coverage Report: {htmlcov_path.absolute()}")
            print(f"   Open in browser: file://{htmlcov_path.absolute()}")

        print("=" * 60 + "\n")

        return token_count

    except Exception as e:
        logger.error(f"Workflow error: {e}", exc_info=True)
        print(f"\n❌ Unexpected error: {str(e)}")
        return 0


def _generate_tests_for_methods(
    methods_data: list,
    save_path: Path,
    folder_structure: str,
    unit_test_agent: UnitTestAgent,
    existing_test_analyzer_agent: ExistingTestAnalyzerAgent,
    focus_message: str = "methods",
) -> int:
    """
    Generate tests for a list of methods.

    Returns:
        Token count
    """
    token_count = 0

    for methods in methods_data:
        method_name = methods.get("method_name", "unknown")
        print(f"  Generating unit tests for: {method_name}")

        content = ""
        existing_test_analysis = None

        if save_path.exists():
            content = read_file(save_path)

            # Analyze existing tests
            existing_test_analysis, token_inc = existing_test_analyzer_agent.invoke(
                content
            )
            token_count += token_inc

        # Generate test code
        code, token_inc = unit_test_agent.invoke(
            methods,
            code=content,
            folder_structure=folder_structure,
            existing_test_analysis=existing_test_analysis,
        )
        token_count += token_inc
        code = clean_code(code)

        # Retry if syntax errors
        retry_count = 0
        while not check_syntax(code) and retry_count < MAX_AGENT_FLOW_COUNT:
            retry_count += 1
            print(f"    Regenerating (syntax error), attempt {retry_count}")
            code, token_inc = unit_test_agent.invoke(
                methods,
                code=read_file(save_path) if save_path.exists() else "",
                folder_structure=folder_structure,
                existing_test_analysis=existing_test_analysis,
            )
            token_count += token_inc
            code = clean_code(code)

        if check_syntax(code):
            save_code(save_path, code)
        else:
            logger.warning(f"Could not generate valid syntax for {method_name}")

    return token_count


def _extract_coverage_number(coverage_str: Optional[str]) -> float:
    """Extract numeric coverage value from percentage string."""
    if not coverage_str:
        return 0.0
    try:
        return float(coverage_str.rstrip("%"))
    except (ValueError, AttributeError):
        return 0.0


def _map_uncovered_to_analysis(uncovered_functions: list, analysis_data: list) -> list:
    """
    Map uncovered functions back to analysis data for re-testing.

    Returns:
        List of method analysis data for uncovered methods
    """
    uncovered_methods = []

    for func_info in uncovered_functions:
        func_name = func_info["function_name"]
        class_name = func_info.get("class_name")

        # Find matching method in analysis data
        for method_data in analysis_data:
            if method_data.get("method_name") == func_name:
                # Check if class name matches (if applicable)
                if class_name:
                    if method_data.get("class_name") == class_name:
                        uncovered_methods.append(method_data)
                else:
                    uncovered_methods.append(method_data)

    return uncovered_methods


# Alias for backward compatibility
workflow = enhanced_workflow
