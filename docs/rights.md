# Licensing and release review

The maintainer confirmed the right to publish the research-derived code in the initial public release. This statement records the maintainer’s confirmation only. It does not attest to a separate institutional review. Public access does not grant a project-wide license.

MIT is the intended license for independently owned contributions once their scope and copyright holders are documented. This plan grants no new rights. The [upstream MIT notices](../THIRD_PARTY_NOTICES.md) remain in effect.

| Component | Source and treatment |
|---|---|
| spectral.py, kinetics.py | Retain SGOOP terms for upstream material. Review local weighting and workflow changes separately. |
| descriptors.py | Retain AMINO terms for the KDE distance. Review geometry and trajectory code separately. |
| optimize.py, data.py | Review the CVE research lineage, including funding and appointment obligations, before licensing. |
| Plotting, tests, synthetic example, packaging and docs | Review independently created portions separately from adapted code. Synthetic inputs alone do not clear the underlying implementation. |
| Research datasets, original scripts, unpublished results and historical Git files | Keep outside the distribution and public history. |

## Review checklist for future releases

1. Check the relevant appointment, duties, sponsorship agreements and resource use against the [UC policy](https://policy.ucop.edu/doc/2100003/CopyrightOwnership). Resolve uncertain portions with [UC San Diego](https://innovation.ucsd.edu/disclose-patent/copyright.html) or exclude them. Store any private correspondence separately.
2. Record the cleared files, revisions and rights holders. Apply MIT only to confirmed independent portions. Retain upstream notices in both source and wheel.
3. Inspect every proposed commit and artifact for private content, including outputs embedded in text. Rebuild and test from the reviewed revision.
4. Obtain explicit publication approval before uploading.
