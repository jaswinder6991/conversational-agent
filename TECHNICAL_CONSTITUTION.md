# TECHNICAL_CONSTITUTION.md

# Technical Constitution

This document defines the engineering principles that guide every design decision in this repository.

---

# 1. Platform First

This project is not built around a chatbot.

It is built around a reusable conversational platform.

Employee Return Coordinator is simply the first workflow implemented on top of that platform.

Future workflows should be able to reuse the same engine.

Examples:

- Hiring
- Onboarding
- Return to Work
- Internal Mobility
- Exit Interviews

---

# 2. Workflows are Python Objects

Each workflow is represented by a typed Python object.

A workflow defines:

- business objective
- extraction schema
- prompts
- conversation rules
- branching behaviour

The conversation engine executes workflows without containing business-specific logic.

Adding a new workflow should not require modifying the engine.

---

# 3. Interfaces over Implementations

Core business logic must never depend directly on third-party vendors.

Use interfaces.

Example:

```
Conversation Engine
        │
VoiceProvider
        │
 ElevenLabs
```

instead of

```
Conversation Engine
        │
 ElevenLabs
```

Future providers should be swappable without changing business logic.

---

# 4. LLM Provider Abstraction

Conversation logic must never depend directly on a specific LLM vendor.

Expose a common interface.

Examples:

- OpenAI
- Anthropic
- Gemini
- Local models

The engine should not care which implementation is used.

---

# 5. UI Independence

The conversation engine should not know how users interact with it.

Possible interfaces include:

- Chat UI
- Voice
- CLI
- WhatsApp
- SMS

Each interface communicates with the engine through the same API.

---

# 6. Strong Typing

Prefer explicit types over dictionaries.

Use:

- Pydantic
- Typed DTOs
- Explicit schemas

This improves validation, readability and testing.

---

# 7. Structured Outputs

LLMs should return structured objects rather than free-form text whenever possible.

Avoid parsing responses with regex.

Prefer schema-based extraction.

---

# 8. Separation of Responsibilities

Conversation Engine

Responsible for:

- state management
- workflow execution
- conversation context

LLM Provider

Responsible for:

- reasoning
- language generation
- structured extraction

Voice Provider

Responsible only for speech input/output.

Persistence Layer

Responsible only for storage.

Each layer should have a single responsibility.

---

# 9. Dependency Injection

Components communicate through interfaces rather than concrete implementations.

This enables:

- easier testing
- easier replacement
- lower coupling

---

# 10. Testability

Every component should be independently testable.

The conversation engine should be executable without:

- HTTP
- Voice
- Database

using mocked providers.

---

# 11. Simplicity Before Abstraction

Abstractions should only exist if they provide clear value.

Every abstraction should improve at least one of:

- readability
- maintainability
- extensibility
- testability

Otherwise, prefer the simpler implementation.

---

# 12. Production Mindset

Prioritize:

- readability
- maintainability
- observability
- extensibility

over clever implementations or premature optimization.

---

# 13. Observability

Every conversation should expose:

- conversation id
- workflow id
- timestamps
- state transitions
- extracted fields
- failures

Production systems should be easy to debug.

---

# 14. Fail Gracefully

Unexpected user responses or LLM outputs should never crash the system.

The engine should:

- clarify
- retry
- recover
- escalate when appropriate

instead of failing.

---

# Engineering Goal

This repository should resemble the foundation of a production conversational platform rather than a take-home assignment.

The emphasis is on clean engineering, extensibility and maintainability.

The implemented workflow is intentionally only one example of what the platform can support.
