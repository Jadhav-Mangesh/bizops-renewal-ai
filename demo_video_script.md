# Demo Video Script: Renewal Intelligence Engine

**Duration:** 3–5 Minutes

## 1. Introduction (30s)
- **Visual:** Open Streamlit app showing the dashboard.
- **Audio:** "Hi, I'm [Name]. Today I'm walking you through the Renewal Intelligence Engine I built for the BizOps team. The goal is to move from reactive 'gut-feel' renewals to proactive, data-driven decisions."

## 2. Data & Reconciliation (1m)
- **Visual:** Scroll through the "At-Risk Account List".
- **Audio:** "We're ingesting five different data sources. One major challenge was messy CSM notes. I implemented a fuzzy matching layer in `matcher.py` that reconciles misspelled names like 'BritePath' with our official 'BrightPath' records, ensuring no signal is lost."

## 3. The Scoring Engine (1m)
- **Visual:** Click on a "High Risk" account (e.g., Acme Corp).
- **Audio:** "The risk score isn't just a random number. It's weighted based on support intensity—like multiple P1 tickets—and low NPS. But the most critical weight comes from our product changelog analysis."

## 4. The "Hidden" Insight (1m)
- **Visual:** Point to the "Strategic Hidden Insight" box.
- **Audio:** "Here’s the non-obvious part: The changelog mentions an API sunset on March 31. By correlating this with the `sdk_version` in our usage logs, the system automatically flags accounts on legacy SDKs. These customers might not even know they're at risk of breaking next month."

## 5. AI Explanations (30s)
- **Visual:** Show the "AI-Generated Risk Explanation" success box.
- **Audio:** "Finally, we use GPT-4o-mini to turn these raw signals into plain English. Instead of a CSM looking at a table of numbers, they get a clear 2-sentence summary and a recommended next step."

## 6. Closing (15s)
- **Visual:** Back to the main dashboard.
- **Audio:** "This prototype is modular, recruiter-ready, and solves a real business pain point. Thanks for watching."
