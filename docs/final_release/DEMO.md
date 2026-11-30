# Three-minute demo script

Use the existing GitHub Copilot acceptance run for case `v51_fresh_03`. Record the saved session or replay the preserved outputs on screen and label them **Recorded production run**. Display only public-safe excerpts. Cover job IDs, private workspace information, credentials and grader materials.

| Time | On screen | Narration |
| --- | --- | --- |
| 0:00-0:25 | CrewForge guest welcome, then Copilot server settings with the public URL | “CrewForge is a multi-agent reasoning assistant. GitHub Copilot connects over public HTTPS. CrewForge needs no account, API key or token.” |
| 0:25-0:55 | Original Copilot `run_task` call, status and terminal result | “The assistant submits one task and gets a job ID. It polls status, then retrieves the answer and sources. This is a recorded production run.” |
| 0:55-1:35 | Open one agent assignment, one grounded calculation and a reviewer decision in the recorded trace | “The trace shows who did the work and which evidence supported the conclusion. This network run passed the Honesty Gate and answered all six requirements.” |
| 1:35-2:15 | Show the original `run_single_agent` call and its answer beside the network answer | “The single agent received the same prompt and returned the same model. It used four calls and took 26.42 seconds. The network used nine calls and took 56.73 seconds.” |
| 2:15-2:43 | Show the benchmark slide and point to the separate releases | “Blinded AI-assisted grading scored the network 99 and the single agent 100 on each of two cases. All four answers earned full factual correctness and coverage. The earlier website case ran on a different release and the network had a partial runtime status.” |
| 2:43-3:00 | Public website, MCP endpoint and repository links | “Judges can submit their own task, inspect agent contributions and run the identical input with one agent.” |

Metrics for the Copilot case are **31,347 tokens and $0.0062299** for the network, and **9,305 tokens and $0.0023749** for the single agent. Use these figures as on-screen labels. If waiting footage is shortened, label the cut and retain the measured elapsed times. This package contains the script. Recording and exporting the final video remain organizer submission steps.

- [Public MCP endpoint](https://crewforge-production-1e4fcb21.up.railway.app/mcp)
- [CrewForge guest website](https://crewforge-production-1e4fcb21.up.railway.app/)
- [GitHub repository](https://github.com/Sushank37/CrewForge)
