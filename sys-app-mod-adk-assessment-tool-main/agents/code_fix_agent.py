from typing import Dict, Any
import json
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from litellm import completion

from config.settings import AppConfig
from utils.prompt_loader import load_prompt


def _generate_fix_impl(config: AppConfig, finding: Dict[str, Any], language: str = "java") -> Dict[str, Any]:
    """Core code fix generation implementation."""
    
    # Extract finding details
    rule_id = finding.get("rule_id", "unknown")
    message = finding.get("message", "vulnerability detected")
    file_path = finding.get("file_path", "")
    code_snippet = finding.get("code", "")
    severity = finding.get("severity", "MEDIUM")
    
    # Load system instruction
    system_instruction = load_prompt("code_fix_agent.txt")
    if not system_instruction:
        raise RuntimeError("Missing prompt: code_fix_agent.txt")
    
    # Build user message for the LLM
    user_message = f"""Generate a code fix for the following {language} vulnerability:

Rule ID: {rule_id}
Severity: {severity}
Message: {message}
File: {file_path}

Vulnerable code:
{code_snippet}

Provide a JSON response with:
- description: brief explanation of the fix (50-200 chars)
- before: vulnerable code example (5-15 lines)
- after: fixed code example (5-15 lines)
- pattern: pipe-separated keywords for matching similar issues

Return ONLY valid JSON, no markdown or explanation."""
    
    # Call the model using litellm.completion
    try:
        response = completion(
            model=config.model_name,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_message}
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        
        # Extract content
        content = response.choices[0].message.content.strip()
        
        # Parse JSON response
        # Try to extract JSON from response (in case there's extra text)
        import re
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            fix_data = json.loads(json_str)
        else:
            fix_data = json.loads(content)
        
        # Validate required fields
        required_fields = ["description", "before", "after", "pattern"]
        for field in required_fields:
            if field not in fix_data or not fix_data[field]:
                return {
                    "success": False,
                    "error": f"Missing or empty required field: {field}",
                    "finding_id": rule_id,
                }
        
        return {
            "success": True,
            "finding_id": rule_id,
            "language": language,
            "fix": {
                "description": fix_data.get("description", ""),
                "before": fix_data.get("before", ""),
                "after": fix_data.get("after", ""),
                "pattern": fix_data.get("pattern", ""),
            }
        }
        
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "error": f"Failed to parse LLM response as JSON: {str(e)}",
            "finding_id": rule_id,
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Code fix generation failed: {str(e)}",
            "finding_id": rule_id,
        }


def build_agent(config: AppConfig) -> Agent:
    """Build Code Fix Agent with ADK framework."""
    instruction = load_prompt("code_fix_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: code_fix_agent.txt")

    model = LiteLlm(model=config.model_name, temperature=0.0)

    def code_fix_generate(finding: Dict[str, Any], language: str = "java") -> Dict[str, Any]:
        """Generate code fix for a vulnerability or code quality issue.

        Args:
            finding: Dictionary with rule_id, message, code, severity, file_path
            language: Programming language (java, python, javascript, typescript, etc)
        Returns:
            Dictionary with success status and fix definition
        """
        return _generate_fix_impl(config, finding, language)

    agent = Agent(
        name="code_fix",
        model=model,
        description="Generates concrete code fixes for security and code quality findings",
        instruction=instruction,
        tools=[code_fix_generate],
    )

    return agent


def code_fix_generate_direct(config: AppConfig, finding: Dict[str, Any], language: str = "java") -> Dict[str, Any]:
    """Direct callable for orchestrator to generate code fixes without ADK tool dispatch."""
    return _generate_fix_impl(config, finding, language)
