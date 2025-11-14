from docling.document_converter import DocumentConverter

# Load the document
converter = DocumentConverter()
doc = converter.convert("/app/examples/CV_mistral.pdf").document


# Inspect doc.texts and doc.key_value_items
print("\n=== PDF Flattened Text Lines (doc.texts) ===\n")
if hasattr(doc, "texts"):
    for i, t in enumerate(doc.texts):
        print(f"Line {i}: {repr(t.text)}")
else:
    print("No doc.texts found")

# Inspect key-value items (sometimes used for labels)
print("\n=== Key-Value Items (doc.key_value_items) ===\n")
if hasattr(doc, "key_value_items"):
    for kv in getattr(doc, "key_value_items", []):
        print(f"{repr(kv.key)} : {repr(kv.value)}")

# Optional: explore full element tree
def explore(el, indent=0):
    pad = "  " * indent
    el_type = getattr(el, "type", None)
    print(f"{pad}- type: {el_type}")
    if hasattr(el, "text"):
        print(f"{pad}  text: {repr(el.text)}")
    if hasattr(el, "key") and hasattr(el, "value"):
        print(f"{pad}  key: {repr(el.key)}, value: {repr(el.value)}")
    if hasattr(el, "items"):
        for idx, it in enumerate(el.items):
            print(f"{pad}  item[{idx}]: {repr(it.text)}")
    if hasattr(el, "children"):
        for child in el.children:
            explore(child, indent + 1)

print("\n=== Element Tree (doc.body.elements) ===\n")
if hasattr(doc, "body") and hasattr(doc.body, "elements"):
    for i, element in enumerate(doc.body.elements):
        print(f"\nElement #{i}:")
        explore(element, indent=1)
else:
    print("No doc.body.elements found")
