import os
import logging
import json
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class LLMEngine:
    def __init__(self):
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self.deployment_name = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
        
        # Defensive check for endpoint trailing slash
        if self.endpoint:
            self.endpoint = self.endpoint.rstrip('/')
        
        self.enabled = all([self.api_key, self.endpoint, self.deployment_name])
        if self.enabled:
            # Check for common placeholders
            placeholders = ["your-api-key", "your-resource-name", "your-deployment-name"]
            if any(p in (self.api_key + self.endpoint + self.deployment_name).lower() for p in placeholders):
                logger.warning(f"Placeholder detected in Azure configuration. API disabled.")
                self.enabled = False
            
            if self.enabled:
                logger.info(f"Connecting to Azure Endpoint: {self.endpoint}")
                logger.info(f"Using Deployment: {self.deployment_name}")
                try:
                    self.client = AzureOpenAI(
                        api_key=self.api_key,
                        api_version=self.api_version,
                        azure_endpoint=self.endpoint
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize Azure OpenAI: {e}")
                    self.enabled = False
        
        if not self.enabled:
            logger.warning("Azure OpenAI disabled or invalid. Using rule-based mock engine.")

    def _get_primary_driver_and_recommendation(self, acc):
        """Rule-based logic to detect the primary risk driver and suggest an action."""
        # Order of priority for recommendations
        if acc.get('p1_ticket_count', 0) >= 1:
            return "Critical Support Escalation", "Initiate immediate executive support escalation for active P1 tickets."
        
        if acc.get('renewal_days_remaining', 365) <= 30:
            return "Urgent Renewal Window", "Launch high-velocity executive outreach this week to secure renewal commitment."
        
        if acc.get('competitor_mention_flag', 0) == 1:
            return "Competitive Threat", "Engage AE to lead a Value Defense session and counter competitor mentions."
        
        if acc.get('usage_change_3m', 0) < -25:
            return "Severe Usage Decline", "Deploy an adoption workshop and a 30-day re-engagement plan for core users."
        
        if acc.get('unresolved_ticket_count', 0) >= 5:
            return "Support Backlog", "Assign a Technical Account Manager to clear the unresolved ticket backlog."
        
        if acc.get('latest_nps', 10) <= 6:
            return "Detractor Sentiment", "Schedule a 'Listen and Recovery' call with stakeholders to address specific NPS feedback."
        
        if acc.get('is_legacy_sdk', False) or acc.get('migration_issue_flag', 0) == 1:
            return "Technical Migration Risk", "Develop a structured technical migration plan to move account off legacy SDKs."
            
        return "General Engagement", "Conduct a standard Executive Business Review to re-align product value with objectives."

    def get_structured_risk_analysis(self, account_data):
        """Generates a polished risk analysis using a hybrid rule-based + AI approach."""
        driver_title, base_recommendation = self._get_primary_driver_and_recommendation(account_data)
        
        if not self.enabled:
            # Enhanced mock return using the rule-based logic
            return {
                "summary": f"{account_data.get('account_name')} is flagged for {driver_title} risk. {account_data.get('top_3_reasons', '')}",
                "next_step": base_recommendation
            }

        # Context for AI
        name = account_data.get('account_name', 'Account')
        score = account_data.get('risk_score', 0)
        reasons = account_data.get('top_3_reasons', 'N/A')
        
        prompt = f"""
        Role: Senior BizOps Analyst
        Task: Refine a risk analysis and recommendation into a concise executive tone.
        
        ACCOUNT: {name} (Risk Score: {score}/100)
        PRIMARY DRIVER: {driver_title}
        ALL SIGNALS: {reasons}
        RAW RECOMMENDATION: {base_recommendation}
        
        Return JSON with:
        1. "summary": A 2-sentence polished summary of the risk situation.
        2. "next_step": A single-sentence, concise, action-oriented version of the recommendation.
        
        Keep it punchy and professional.
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=250,
                temperature=0.2
            )
            data = json.loads(response.choices[0].message.content)
            # Standardize key name if AI deviates
            if "next_step" not in data and "action" in data:
                data["next_step"] = data["action"]
            return data
        except Exception as e:
            logger.error(f"Azure OpenAI Polishing Error: {e}")
            return {
                "summary": f"{name} is at {account_data.get('risk_tier')} risk due to {driver_title}. {reasons}",
                "next_step": base_recommendation
            }

    def translate_to_english(self, text):
        """Translates non-English feedback to English."""
        if not self.enabled:
            return f"[MOCK TRANSLATION]: {text} (Translation requires active Azure OpenAI API)"

        if not text or len(text.strip()) < 5:
            return text

        prompt = f"""
        Translate the following customer feedback to English. 
        If the text is ALREADY in English, just return it exactly as is.
        If it's in another language, return ONLY the English translation.
        
        FEEDBACK: {text}
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Translation Error: {e}")
            print(f"DEBUG: Translation Error: {str(e)}")
            return "Translation unavailable at this time."
