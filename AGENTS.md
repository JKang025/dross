# Codex Project Rules

## Python Style
- Prefer type annotations for all functions and variables when practical.
- Favor a functional, data‑flow style: avoid in‑place mutation and use new variables at each transformation step (e.g., `prompt = ...` then `parsed_prompt = transform(prompt)`).
- Avoid comments unless behavior is complex and not obvious from the code.

## Tests
- Prioritize quality over quantity: each test should target a distinct edge case or behavior, with minimal overlap.
