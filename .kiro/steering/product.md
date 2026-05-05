**Project Name**  
SampleStore Incident & Readiness Agent – MongoDB ODL Sample

---

**Purpose**

This project is an **educational, end-to-end sample** that shows developers and architects how to build a **real-time, governed AI agent on top of an Operational Data Layer (ODL)** using MongoDB.  
The goal is not to ship a production agent, but to demonstrate **patterns and building blocks** (ODL, semantic layer, LangGraph, MongoDB MCP Server, audit, simple UI) that they can copy into their own systems to detect degradations, understand impact, and decide what to do next.

---

**Target users**

- **Application developers** who want to learn how to implement AI agents that call tools and work with **live operational data**, not just RAG over documents.  
- **Solution / data / platform architects** who want a **reference architecture** for:
  - structuring an ODL on MongoDB for agents,  
  - adding a semantic layer for governance,  
  - safely wiring agents to live databases.

---

**Key features of the sample**

1. **Operational Data Layer (ODL) on MongoDB**  
   - Uses MongoDB Atlas as a **single, governed source of truth** for operational data from SampleStore (stores, payments, devices, incidents, etc.).  
   - Ingests fresh operational events (simulated; can be backed by Atlas Stream Processing in a real deployment).

2. **LangGraph-based AI agent**  
   - Agent graph built with LangGraph to orchestrate:
     - routing (does this need data or not?),  
     - semantic retrieval and mapping,  
     - validation,  
     - execution via tools,  
     - and response synthesis.

3. **Semantic layer, retrieval, and mapping**  
   - Incident types, health thresholds, SLAs, client priorities, and allowed operations stored as **MongoDB documents**.  
   - Atlas Vector Search over semantic descriptions for **semantic retrieval**.  
   - LLM node that maps natural-language questions to a **structured semantic plan** (collections, fields, filters, operations, relations, access policy).

4. **MongoDB MCP Server integration**  
   - Executor node uses **MongoDB MCP Server** (read-only in the demo) to run validated queries against the ODL.  
   - Validator decides what is allowed; MCP executes, so you **don’t need to hand-roll a generic query builder**.

5. **Audit trail and data lifecycle**  
   - Every agent run writes an **execution log** to MongoDB:
     - route taken, semantic mapping, validation result, executed queries, and response summary.  
   - TTL indexes demonstrate **log retention & lifecycle** patterns, with room to extend to long-term archival (e.g. MongoDB Online Archive).

6. **Simple UI (Streamlit)**  
   - A lightweight **Streamlit UI** that provides:
     - a **chat interface** to talk to the agent.  
   - Keeps focus on backend patterns while giving a **concrete, demo-friendly UX**.

---

**Design philosophy**

- **Education-first:** prioritize clarity of architecture and code over “magic”. Each step (ODL → semantic layer → agent → validator → MCP → audit) is explicit.  
- **Showcase MongoDB breadth, but intentionally:** use Atlas as ODL, Atlas Stream Processing (conceptually / simulated), Atlas Vector Search, MongoDB checkpointer, MongoDB MCP Server, and TTL/indexing **only where they make architectural sense**, not just to tick boxes.

---

**Learning objectives**

- Teach how to design a **MongoDB-backed ODL** that is suitable for real-time AI agents.  
- Show how to move business rules and policies into a **semantic layer in MongoDB**, instead of burying them in prompts.  
- Demonstrate a **safe, tool-using agent pattern** with LangGraph + MongoDB MCP Server + validator logic.  
- Provide a concrete, end-to-end example (with a small UI) that developers can clone, run locally, and adapt to their own domains.