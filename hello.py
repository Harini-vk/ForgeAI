
import json
from pprint import pprint

from src.tools.registry import (
    get_tool_schemas,
    execute_tool
)


allowed_tools = ["calculator", "csv_lookup"]


print("TEST 1: Tool discovery")

schemas = get_tool_schemas(allowed_tools)

print(json.dumps(schemas, indent=4))


print("\nTEST 2: Calculator execution")

pprint(execute_tool(
    name="calculator",
    arguments={
        "expression": "15 * 450 + 5 * 1200"
    },
    allowed_tools=allowed_tools
))


print("\nTEST 3: CSV lookup execution")

pprint(execute_tool(
    name="csv_lookup",
    arguments={
        "filename": "catalogue.csv",
        "column": "item_id",
        "value": "P002"
    },
    allowed_tools=allowed_tools,
    document_dir="sampledocs"
))


print("\nTEST 4: Unauthorized tool")

pprint(execute_tool(
    name="weather",
    arguments={"city": "Chennai"},
    allowed_tools=allowed_tools
))


print("\nTEST 5: Unknown tool")

pprint(execute_tool(
    name="send_email",
    arguments={},
    allowed_tools=allowed_tools
))


print("\nTEST 6: Invalid argument type")

pprint(execute_tool(
    name="calculator",
    arguments={"expression": 123},
    allowed_tools=allowed_tools
))


print("\nTEST 7: Attempt to override document directory")

pprint(execute_tool(
    name="csv_lookup",
    arguments={
        "filename": "catalogue.csv",
        "column": "item_id",
        "value": "P002",
        "document_dir": "../../"
    },
    allowed_tools=allowed_tools,
    document_dir="sampledocs"
))


print("\nTEST 8: Tool execution failure")

pprint(execute_tool(
    name="calculator",
    arguments={"expression": "10 / 0"},
    allowed_tools=allowed_tools
))


print("\nTEST 9: Current date execution")

pprint(execute_tool(
    name="current_date",
    arguments={},
    allowed_tools=["current_date"]
))
