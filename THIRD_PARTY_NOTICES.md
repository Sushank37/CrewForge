# Third-party architecture references

CrewForge V7 independently implements several coordination ideas examined in [Ruflo](https://github.com/ruvnet/ruflo) at commit `5a5f776f6d061b12ea0ca03b5ea285f85c3a6868`. No upstream implementation source, packages, scripts or plugins were incorporated.

Conceptual references include recipient acknowledgements, exact inbox replay, fenced ownership checks, event-driven task completion, and bounded handoff. CrewForge uses SQLite transactions, its existing Python scheduler, and application-owned artifact references. Upstream source and component details are listed in the [architecture audit](docs/v7-ruflo-architecture-audit.md).

Ruflo is available under the [MIT License at the pinned commit](https://github.com/ruvnet/ruflo/blob/5a5f776f6d061b12ea0ca03b5ea285f85c3a6868/LICENSE). Copyright (c) 2024–2026 ruvnet.

## Live research dependencies

CrewForge uses Protego for robots.txt interpretation and publicsuffixlist for registrable-domain grouping with its packaged Public Suffix List. Both packages are installed as locked dependencies. Protego uses the BSD 3-Clause license. Publicsuffixlist and the Public Suffix List use MPL 2.0. [Protego](https://github.com/scrapy/protego) · [publicsuffixlist](https://pypi.org/project/publicsuffixlist/) · [Public Suffix List](https://publicsuffix.org/)
