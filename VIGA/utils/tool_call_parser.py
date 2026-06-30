"""Tool call parser for JSON-format responses (e.g., from Qwen model).

This module parses tool calls from JSON text format and converts them
to OpenAI-style tool_call format for VIGA compatibility.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ToolCall:
    """Mock ToolCall object for JSON format responses."""
    id: str
    type: str = "function"
    
    @property
    def function(self):
        class Function:
            def __init__(self, name, arguments):
                self.name = name
                self.arguments = arguments
        return Function(
            name=self.id.split("_")[0] if "_" in self.id else self.id,
            arguments="{}"
        )
    
    def model_dump(self):
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments
            }
        }


class MockMessage:
    """Mock message object for JSON format responses.
    
    This wraps a message with parsed tool_calls to match OpenAI's message format.
    """
    def __init__(self, content: str, tool_calls: List[Dict]):
        self.content = content
        self._tool_calls = tool_calls
    
    @property
    def tool_calls(self):
        return self._tool_calls
    
    @tool_calls.setter
    def tool_calls(self, value):
        self._tool_calls = value


def extract_json_from_content(content: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from markdown code blocks or raw text.

    Args:
        content: The content string that may contain JSON.

    Returns:
        Parsed JSON dict or None if parsing fails.
    """
    if not content:
        return None

    # Try to extract from markdown code blocks
    patterns = [
        r'```json\s*([\s\S]*?)\s*```',
        r'```\s*([\s\S]*?)\s*```',
    ]

    for pattern in patterns:
        match = re.search(pattern, content)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                continue

    # Try parsing the entire content as JSON
    try:
        return json.loads(content.strip())
    except json.JSONDecodeError:
        pass

    return None


def parse_tool_call(content: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Parse a tool call from JSON text format.

    Handles formats like:
        {"tool": "func_name", "content": "..."}
        {"tool_call": {"tool": "func_name", ...}}
        {"tool_call": "func_name", ...}
        {"name": "func_name", "arguments": "..."}

    Args:
        content: The model response content containing JSON.

    Returns:
        Tuple of (tool_name, tool_arguments) or (None, None) if parsing fails.
    """
    json_obj = extract_json_from_content(content)
    if not json_obj:
        return None, None

    tool_name = None
    tool_args = {}

    # Format: {"tool_call": {"tool": "name", "content": "..."}}
    if "tool_call" in json_obj:
        tc = json_obj["tool_call"]
        if isinstance(tc, dict):
            tool_name = tc.get("tool") or tc.get("name")
            if "content" in tc:
                tool_args = {"content": tc["content"]}
            else:
                # Copy other fields as args
                tool_args = {k: v for k, v in tc.items() if k not in ["tool", "name"]}
        elif isinstance(tc, str):
            tool_name = tc

    # Format: {"tool": "name", "content": "..."}
    elif "tool" in json_obj:
        tool_name = json_obj.get("tool")
        # Collect all other fields as arguments
        tool_args = {}
        for k, v in json_obj.items():
            if k != "tool":
                tool_args[k] = v
        # Prefer "content" field for content
        if "content" in tool_args and len(tool_args) > 1:
            pass  # Keep content as-is
        elif "content" in tool_args:
            pass

    # Format: {"name": "func_name", "arguments": {...}}
    elif "name" in json_obj and "arguments" in json_obj:
        tool_name = json_obj["name"]
        args_str = json_obj["arguments"]
        if isinstance(args_str, str):
            try:
                tool_args = json.loads(args_str)
            except json.JSONDecodeError:
                tool_args = {"content": args_str}
        else:
            tool_args = args_str

    # Format: {"tool": "name", "thought": "...", "code": "...", "code_diff": "..."}
    elif "tool" in json_obj and any(k in json_obj for k in ["thought", "code", "code_diff"]):
        tool_name = json_obj.get("tool")
        tool_args = {}
        for k in ["thought", "code", "code_diff", "content"]:
            if k in json_obj:
                tool_args[k] = json_obj[k]

    # Format: {"name": "func_name", "arguments": {...}}
    elif "name" in json_obj and "arguments" in json_obj:
        tool_name = json_obj["name"]
        args_str = json_obj["arguments"]
        if isinstance(args_str, str):
            try:
                tool_args = json.loads(args_str)
            except json.JSONDecodeError:
                tool_args = {"content": args_str}
        else:
            tool_args = args_str

    if tool_name:
        return tool_name, tool_args

    return None, None


def json_to_tool_calls(content: str, call_id_prefix: str = "call_") -> List[Dict[str, Any]]:
    """Convert JSON text format to OpenAI-style tool_calls.

    Args:
        content: The model response content.
        call_id_prefix: Prefix for generated call IDs.

    Returns:
        List of tool_call dicts in OpenAI format.
    """
    tool_name, tool_args = parse_tool_call(content)
    if not tool_name:
        return []

    call_id = f"{call_id_prefix}json_{tool_name}"

    return [{
        "id": call_id,
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(tool_args, ensure_ascii=False) if tool_args else "{}"
        }
    }]


def extract_code(content: str) -> Optional[str]:
    """Extract Blender Python code from JSON tool call.

    Looks for 'code', 'code_diff', 'thought' fields in the JSON.

    Args:
        content: The model response content.

    Returns:
        Extracted code string or None.
    """
    json_obj = extract_json_from_content(content)
    if not json_obj:
        return None

    # Check common code fields
    for key in ["code", "full_code", "blender_code"]:
        if key in json_obj:
            return json_obj[key]

    # Check nested in tool_call
    if "tool_call" in json_obj:
        tc = json_obj["tool_call"]
        if isinstance(tc, dict):
            for key in ["code", "full_code", "blender_code"]:
                if key in tc:
                    return tc[key]

    return None


class ToolCallParser:
    """Parser class that handles both JSON and standard tool call formats.

    Usage:
        parser = ToolCallParser()

        # For JSON format (Qwen)
        if message.content and not message.tool_calls:
            parsed = parser.parse_json_response(message.content)

        # For standard format (GPT-4)
        if message.tool_calls:
            parsed = parser.parse_standard_response(message)
    """

    def __init__(self, call_id_prefix: str = "call_"):
        self.call_id_prefix = call_id_prefix
        self.call_counter = 0

    def next_call_id(self) -> str:
        self.call_counter += 1
        return f"{self.call_id_prefix}{self.call_counter}"

    def parse_json_response(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse a JSON format response and return tool call info.

        Args:
            content: The model response content string.

        Returns:
            Dict with 'tool_name', 'tool_args', 'tool_calls' keys, or None.
        """
        tool_name, tool_args = parse_tool_call(content)
        if not tool_name:
            return None

        return {
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_calls": [{
                "id": self.next_call_id(),
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(tool_args, ensure_ascii=False) if tool_args else "{}"
                }
            }]
        }

    def parse_standard_response(self, message) -> Dict[str, Any]:
        """Parse a standard OpenAI message with tool_calls.

        Args:
            message: OpenAI message object with tool_calls attribute.

        Returns:
            Dict with 'tool_name', 'tool_args', 'tool_calls' keys.
        """
        if not message.tool_calls:
            return {"tool_name": None, "tool_args": None, "tool_calls": []}

        tool_call = message.tool_calls[0]
        return {
            "tool_name": tool_call.function.name,
            "tool_args": json.loads(tool_call.function.arguments),
            "tool_calls": [tc.model_dump() for tc in message.tool_calls]
        }


from utils.common import get_model_response


# Tool name aliases (Qwen's expected names -> VIGA's actual names)
TOOL_ALIASES = {
    "create_scene": "execute_and_evaluate",
    "create_object": "execute_and_evaluate",
    "add_object": "execute_and_evaluate",
    "modify_scene": "execute_and_evaluate",
    "get_scene_info": "get_scene_info",
    "initialize_plan": "initialize_plan",
    "end": "end",
}


def patch_generator_agent():
    """Monkey-patch GeneratorAgent to support JSON format tool calls.

    This patches the run() method to handle JSON format responses
    from models like Qwen that don't support function calling.
    """
    from agents.generator import GeneratorAgent

    original_run = GeneratorAgent.run

    async def patched_run(self):
        """Patched run method that handles JSON tool calls."""
        import json
        from agents.tool_client import ExternalToolClient

        print("\n=== Running generator agent (JSON tool call mode) ===\n")

        # If init.py is in the tool servers, auto-call reconstruct_full_scene
        try:
            if any("init.py" in server for server in self.tool_client.tool_servers):
                print("=== Auto-calling init.reconstruct_full_scene ===")
                _ = await self.tool_client.call_tool("reconstruct_full_scene", {})
                print("=== init.reconstruct_full_scene finished ===")
        except Exception as e:
                print(f"Warning: auto init reconstruct_full_scene failed: {e}")

        parser = ToolCallParser()

        # Add JSON format instruction for non-function-calling models
        json_instruction = """
[JSON Response Format for Tool Calls]
Since this model does not support function calling, you MUST respond with a JSON object describing the tool to call.

For execute_and_evaluate tool, you MUST include these fields:
- "tool": "execute_and_evaluate"
- "thought": Your reasoning about the current scene and what code to write
- "code_diff": Line-level edits in format "-: lines to remove\\n+: lines to add"
- "code": The COMPLETE Blender Python code with camera, objects, materials, and render

Example response:
```json
{
  "tool": "execute_and_evaluate",
  "thought": "I need to create a simple desk lamp with base, arm and lampshade",
  "code_diff": "-: []\\n+: import bpy",
  "code": "import bpy\\nimport math\\n\\n# Clear scene\\nbpy.ops.wm.read_factory_settings(use_empty=True)\\n# ... more code ..."
}
```

IMPORTANT: The "code" field must contain valid Blender Python code that will be executed!
"""
        
        # Add instruction to system prompt if memory only has system message
        if len(self.memory) <= 1:
            self.memory.append({
                "role": "user",
                "content": [{"type": "text", "text": json_instruction}]
            })

        for i in range(self.config.get("max_rounds")):
            print(f"=== Round {i} ===\n")

            # Prepare chat args
            print("Prepare chat args...")
            memory = self.prompt_builder.build_memory(self.memory)
            tool_configs = self.tool_client.tool_configs
            tool_configs = [x for v in tool_configs.values() for x in v]
            
            # Check if model supports function calling
            model = self.config.get("model", "")
            use_function_calling = "gpt" in model.lower() or "claude" in model.lower()
            
            if not use_function_calling or self.config.get("no_tools"):
                # JSON format mode (Qwen, etc.) - don't pass tools, use text format
                # Add JSON format instruction to the last user message
                json_instruction = """

[JSON Response Format for Tool Calls]
IMPORTANT: Since this model does not support function calling, you MUST respond with a JSON object.
You have TWO main tools available:

1. **assemble_meshes**: Load and arrange 3D mesh files (GLB) in Blender
   - Use this when you have pre-generated mesh files to assemble
   - Parameters: thought, layout (arrangement description), camera_position, lighting

2. **execute_and_evaluate**: Execute custom Blender Python code
   - Use this to create scenes programmatically or modify loaded meshes
   - Parameters: thought, code (Blender Python code)

Example responses:

For assemble_meshes:
```json
{
  "tool": "assemble_meshes",
  "thought": "I need to load the mesh files and arrange them. The desk lamp consists of a base, arm, and shade that should be stacked vertically.",
  "layout": "Place the lamp base at origin, position the arm on top of the base, attach the shade to the top of the arm. All parts are already mesh files in the assets directory.",
  "camera_position": "(5, -5, 3)",
  "lighting": "warm three-point lighting"
}
```

For execute_and_evaluate:
```json
{
  "tool": "execute_and_evaluate",
  "thought": "I need to create a simple desk lamp scene with a base, arm, and shade.",
  "code": "import bpy\\n# Create objects and materials here..."
}
```
"""
                if memory and memory[-1]["role"] == "user":
                    if isinstance(memory[-1]["content"], list):
                        memory[-1]["content"].append({"type": "text", "text": json_instruction})
                    else:
                        memory[-1]["content"] += json_instruction
                
                chat_args = {"model": self.config.get("model"), "messages": memory, **self.init_chat_args}
            else:
                # Standard function calling mode (GPT-4, Claude, etc.)
                chat_args = {
                    "model": self.config.get("model"),
                    "messages": memory,
                    "tools": tool_configs,
                    "tool_choice": "auto",
                    **self.init_chat_args
                }

            # Generate response
            print("Generate response...")
            responses = get_model_response(
                self.client, chat_args, self.config.get("num_candidates", 1)
            )
            raw_message = responses[0].choices[0].message

            # Check if we have tool_calls (standard) or need to parse JSON
            tool_name = None
            tool_arguments = None
            is_json_format = False

            if raw_message.tool_calls:
                # Standard format
                parsed = parser.parse_standard_response(raw_message)
                tool_name = parsed["tool_name"]
                tool_arguments = parsed["tool_args"]
                message = raw_message
            elif raw_message.content:
                # JSON format - try to parse
                parsed = parser.parse_json_response(raw_message.content)
                if parsed:
                    tool_name = parsed["tool_name"]
                    tool_arguments = parsed["tool_args"]
                    is_json_format = True
                    # Create a mock message wrapper for _update_memory compatibility
                    message = MockMessage(
                        content=raw_message.content,
                        tool_calls=parsed["tool_calls"]
                    )
                else:
                    message = raw_message
            else:
                message = raw_message

            if not tool_name:
                print("No tool call detected, ending.")
                break

            # Apply tool name alias if needed (for Qwen -> VIGA mapping)
            original_tool_name = tool_name
            tool_name = TOOL_ALIASES.get(tool_name, tool_name)

            # Update function name in tool_calls for JSON format
            if is_json_format and hasattr(message, '_tool_calls') and message._tool_calls:
                for tc in message._tool_calls:
                    if 'function' in tc:
                        tc['function']['name'] = tool_name

            print(f"Call tool {tool_name} (original: {original_tool_name})...")
            print(f"Arguments: {tool_arguments}")

            # Execute tool
            tool_response = await self.tool_client.call_tool(tool_name, tool_arguments or {})

            if tool_response.get('require_verifier', False):
                verifier_result = await self.verifier.run({
                    "argument": tool_arguments,
                    "execution": tool_response,
                    "init_plan": self.init_plan
                })
                tool_response['verifier_result'] = verifier_result

            # Update and save memory
            print("Update and save memory...")
            self._update_memory({"assistant": message, "user": tool_response})
            self._save_memory()

            if tool_name == "end":
                break

        print("\n=== Finish generator process ===\n")

    GeneratorAgent.run = patched_run
    print("[ToolCallParser] GeneratorAgent patched to support JSON tool calls")


# CLI test
if __name__ == "__main__":
    test_cases = [
        # Case 1: Markdown code block
        '''```json
{
  "tool": "execute_and_evaluate",
  "content": "Create a simple scene"
}
```''',

        # Case 2: tool_call nested
        '''```json
{
  "tool_call": {
    "tool": "get_scene_info",
    "content": "Get current scene state"
  }
}
```''',

        # Case 3: tool_call as string
        '''{"tool_call": "initialize_plan"}''',

        # Case 4: name and arguments
        '''{"name": "execute_and_evaluate", "arguments": {"thought": "test", "code": "import bpy"}}''',

        # Case 5: Blender exec format
        '''```json
{
  "tool_call": {
    "tool": "execute_and_evaluate",
    "thought": "Step by step reasoning",
    "code_diff": "-: []\n+: import bpy",
    "code": "import bpy\\nprint('hello')"
  }
}
```''',
    ]

    print("Testing ToolCallParser...\n")
    parser = ToolCallParser()

    for i, content in enumerate(test_cases, 1):
        print(f"Test {i}:")
        result = parser.parse_json_response(content)
        if result:
            print(f"  Tool: {result['tool_name']}")
            print(f"  Args: {result['tool_args']}")
        else:
            print("  Failed to parse")
        print()

    # Test extract_code
    print("Testing extract_code...")
    code = extract_code(test_cases[4])
    print(f"Extracted code: {code[:100] if code else None}...")
