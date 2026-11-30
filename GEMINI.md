# cleanaudio — Engineering & Design Principles

## Core Constraints & Rules

1. **Zero Persistence / No User Data Storage**
   - No database, no accounts, no authentication.
   - No persistent storage of user data, uploaded files, or processed results. Ever.
   - All processing is ephemeral and in-memory or immediately removed upon completion or delivery.

2. **Extreme Simplicity in UX**
   - UX must be extremely simple: a non-technical person must understand every screen instantly.
   - Zero cognitive overload. Clear single-purpose workflows.

3. **No Visual or Text Clutter**
   - No badges, tags, taglines, marketing copy, feature lists, icons-for-decoration, or any text that is not strictly needed to complete the task.
   - Keep only essential functional elements and instructional clarity required to get the job done.

4. **Design Source of Truth**
   - Follow `/web/DESIGN.md` for all UI.
   - All visual design (colors, typography, spacing, border radii, shadows, buttons, inputs) is strictly governed by `DESIGN.md` and mapped tokens in `/web/src/styles/tokens.css`.
   - Do not invent styles that contradict it.

5. **Input Limits**
   - Maximum input audio/video length: **25 minutes**.
   - Maximum input file size: **2 GB**.
