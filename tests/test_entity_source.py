import json
from source_resolver import read_source

source_id = "75f9814af1294ce3b52fcbd90108e9f1"

print("\n=== ENTITY GRAPH TEST STARTED ===")

result = read_source(source_id)

print(json.dumps(
    result,
    indent=2,
    ensure_ascii=False,
    default=str
))

assert result.get("status") == "success", \
    "Entity graph retrieval failed"

assert result.get("source_type") == "entity_graph", \
    "Unexpected source type"

assert result.get("content"), \
    "Entity graph content is empty"

print("\n=== ENTITY GRAPH TEST PASSED ===")