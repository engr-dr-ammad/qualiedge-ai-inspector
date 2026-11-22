# Prior-art search protocol (22 November 2026)

This records how the novelty statement in the paper was checked, so others can repeat or extend the search.

## Concept elements

Each prior work was scored on these elements:

| Code | Element |
| --- | --- |
| E1 | Retrofit on installed machines without changing their control program |
| E2 | Detection learned from healthy operation only |
| E3 | AI layer runs beside existing limit alarms |
| E4 | Rule checks from machine documentation combined with the learned model |
| E5 | Agent that maps detections to a fixed list of bounded actions |
| E6 | Every action needs a named person's approval, with an audit log |
| E7 | Runs on an edge computer at the machine |
| E8 | Tested against a per-sensor limit baseline at matched calibration false-alarm rate on several public machine datasets |

## Sources and search strings

The search used web search over arXiv, IEEE Xplore, MDPI, ScienceDirect, Springer, ACL Anthology and AAAI, plus Google Patents pages, Justia and USPTO full-text pages indexed by search engines, and vendor product pages.

Google Scholar, Scopus, Espacenet and DPMA could not be queried directly. This is the main gap in the search.

Queries combined three term groups:

- **Retrofit terms:** retrofit, legacy machine, brownfield, existing PLC, non-intrusive.
- **Detection terms:** anomaly detection, one-class, healthy or normal data, condition monitoring, predictive maintenance.
- **Agent terms:** agent, LLM agent, human-in-the-loop, operator approval, recommended action, decision support.

Patent queries also used "operator approve", "recommended action" and "edge device".

Inclusion rule: a work was kept if it covered at least three elements, or at least two of E3, E5, E6 and E8.

## Works retained

**Papers (13):**

- Vyas & Mercangöz, OperAItor (arXiv 2611.05179)
- Vyas, Gill et al., From Detection to Action (arXiv 2606.28011)
- Graul et al. (Applied Sciences 16:5428)
- Open-weight LLM agent for wind-turbine condition monitoring (ScienceDirect S2666546826001540; full text not opened)
- Hoang et al., MAKA (arXiv 2605.04003)
- Murthy et al. (PHM Society 2024)
- Gill et al. (IEEE ETFA 2025)
- OpS-EWMA-LLM (Sustainability 18:132)
- Goetz & Humm (AI 6:91)
- Di Maggio (Applied Sciences 15:11515)
- O'Donncha et al. (ACL 2026 Industry)
- Kim et al., AEGIS (AAAI 2026)
- Bangert (SPE-187936, 2017), counted together with Politecnico di Torino (IEEE ICCAD 2025)

**Patents (7):** WO2015104691A2, US11181899B2, US11036199B2, US10176320B1, CA3128957A1, WO2020250247A2 and US20240361757 (full text not opened).

**Products (6):**

- Augury Industrial AI Workforce
- Rockwell FactoryTalk Analytics GuardianAI
- Siemens Anomaly Detection for Industrial Edge
- Siemens Senseye
- Siemens Industrial Copilot agents
- Hilscher netFIELD and Softing edgeConnector

## Result

Every element E1 to E7 has prior art. No retained work covered E8, or all eight elements together.

This is a structured but not exhaustive search. It is not a legal patent search.
