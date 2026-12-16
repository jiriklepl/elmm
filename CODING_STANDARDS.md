# Coding standards

Judgement calls for review; the hooks enforce formatting and static analysis.

- **ELMM fidelity.** A refactor leaves the outputs byte-identical (`tools/golden.py`). A behaviour change moves toward ELMM and is checked against the Fortran build. A remaining difference is listed under README "Known differences" or rejected at start-up.
- **Quirks.** Code that reproduces an ELMM quirk cites its README entry; a new quirk gets one.
- **Glossary.** Use the terms of `GLOSSARY.md`, not the ones it lists under _Avoid_.
- **README.** The supported subset, the known differences and the ctest list follow the change.
- **RAII.** Owning types release resources; callers make no explicit close or release calls.
