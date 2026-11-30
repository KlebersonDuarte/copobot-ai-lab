# Python ↔ C++ communication

These are two separate design decisions:

- **JSON** is a text format for structuring data, for example `{"version": 1, "observation": [0.2, 0.7]}`.
- **UDP** is a datagram transport protocol. It does not define the message structure and does not guarantee delivery, ordering, or duplicate-free transmission.

The project will first test the logic without networking. When a C++ simulator exists, we will define versioned messages, validation, size limits, timeouts, and behavior for missing responses. Communication will be local and educational; do not expose a robot-control port to the internet.
