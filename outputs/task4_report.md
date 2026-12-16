# Task 4: Prompt Engineering Toolkit

**Model Tested:** `gemini-3.5-flash-lite`

## 1. Golden Set Ticket Classification (`temperature=0.0`, N=15)

| Prompt Version | File | Category Acc | Priority Acc | Joint Exact Match | Strict JSON Compliance |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v1_basic` | `prompts/v1_basic.txt` | 13/15 | 11/15 | **10/15 (66.7%)** | 0/15 |
| `v2_structured` | `prompts/v2_structured.txt` | 15/15 | 15/15 | **15/15 (100.0%)** | 15/15 |
| `v3_few_shot` | `prompts/v3_few_shot.txt` | 15/15 | 15/15 | **15/15 (100.0%)** | 15/15 |

### Ticket Mismatches & Edge Cases

- **`v1_basic` mismatches (5):** T01 (expected `Billing / High`, got `Billing / Medium`), T03 (expected `Billing / Medium`, got `Billing / High`), T08 (expected `Technical / Low`, got `None / Low`), T10 (expected `Technical / Medium`, got `None / Low`), T14 (expected `Account / Medium`, got `Account / High`)
- **`v2_structured` mismatches (0):** None (100% exact match)
- **`v3_few_shot` mismatches (0):** None (100% exact match)

## 2. Chain-of-Thought Evaluation (5 Word Problems, `temperature=0.0`)

- **Without CoT (Direct numeric answer):** **5/5**
- **With CoT ('Think step by step'):** **5/5**

| Problem | Expected | Direct Answer | Direct OK? | CoT Answer | CoT OK? |
| :--- | ---: | ---: | :---: | ---: | :---: |
| WP1 | 220 | 220.0 | Yes | 220.0 | Yes |
| WP2 | 6 | 6.0 | Yes | 6.0 | Yes |
| WP3 | 5 | 5.0 | Yes | 5.0 | Yes |
| WP4 | 18 | 18.0 | Yes | 18.0 | Yes |
| WP5 | 12 | 12.0 | Yes | 12.0 | Yes |

## 3. Sampling Comparison: Temperature (0, 0.7, 1.2) & Top-P (0.3 vs 0.95)

**Prompt:** `Write a punchy, imaginative 2-sentence launch tagline and micro-pitch for BrewMind, an AI-powered smart coffee mug.`

| Setting | Temperature | Top-P | Unique Outputs (/5) | Unique Vocabulary Words | Sample Output #1 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `temp_0.0` | 0.0 | 0.95 | **5/5** | 126 | **Tagline:** Never suffer a lukewarm sip again with BrewMind, the AI mug that learns your palate and keeps your coffee at the absolute edge ... |
| `temp_0.7` | 0.7 | 0.95 | **5/5** | 111 | **Tagline:** Never suffer through lukewarm mediocrity again; meet the first smart mug with a mind of its own. **Micro-Pitch:** BrewMind lear... |
| `temp_1.2` | 1.2 | 0.95 | **5/5** | 101 | **Tagline:** Your coffee, brilliantly alive. **Micro-Pitch:** BrewMind is the world's first AI-powered smart mug that learns your palate, pr... |
| `top_p_0.3_temp_1.0` | 1.0 | 0.3 | **5/5** | 116 | **Tagline:** Never suffer a lukewarm sip again with BrewMind, the AI-powered mug that reads your mood and brews your caffeine destiny. **Mic... |
| `top_p_0.95_temp_1.0` | 1.0 | 0.95 | **5/5** | 134 | **Tagline:** Never suffer a lukewarm sip again with BrewMind, the world's first AI mug that learns your palate and keeps every drop at your ... |

## 4. Structured Resume Extraction & Pydantic Validation (N=5)

- **Without JSON Mode (Plain Prompt):** **5/5 invalid** (strict `json.loads` + Pydantic), exact `years_experience` matches: 0/5
- **With JSON Mode (`response_mime_type='application/json'` + `response_schema`):** **0/5 invalid**, exact `years_experience` matches: 5/5

| Resume | Plain Valid? | Plain Error / Note | JSON Mode Valid? | JSON Mode Extracted Output |
| :--- | :---: | :--- | :---: | :--- |
| R01 | No | JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Yes | { "name": "Priya Sharma", "skills": [ "Python", "FastAPI", "PostgreSQL", "Docker" ], "years_experience": 6.0 } |
| R02 | No | JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Yes | { "name": "Rohan Mehta", "skills": [ "React", "TypeScript", "GraphQL", "AWS Lambda" ], "years_experience": 3.5 } |
| R03 | No | JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Yes | { "name": "Ananya Iyer", "skills": [ "PyTorch", "scikit-learn", "SQL", "Airflow" ], "years_experience": 6.0 } |
| R04 | No | JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Yes | { "name": "Karthik Rajan", "skills": [ "Kubernetes", "Terraform", "Go", "Prometheus" ], "years_experience": 8.0 } |
| R05 | No | JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Yes | { "name": "Meera Krishnan", "skills": [ "Java", "Spring Boot", "MySQL", "Redis" ], "years_experience": 1.5 } |

## 5. Three Deliberately Bad Prompts Rewritten & Improved

### 1. Customer Apology Email
- **Why the rewrite improves output:** Replaces a vague 6-word request with specific persona, audience, facts, credit resolution, length limit, and zero bracketed placeholders.
- **Bad Prompt:** `write email to customer about delay`
- **Bad Output:**
```text
Here are three options, ranging from formal to friendly, depending on your business style. Just fill in the bracketed information.

### Option 1: Professional & Direct (Best for most situations)

**Subject:** Update regarding your order [Order Number]

Dear [Customer Name],

We are writing to let you know that your recent order, [Order Number], is experiencing a brief delay. 

We had expected to ship your items by [Original Date], but due to [brief reason, e.g., unexpected shipping delays / a quality control check / high demand], we now expect your order to ship on [New Date]. 

We sincerely apologize for this inconvenience and for any disruption it may cause. We are doing everything we can to get your order to you as quickly as possible. 

If you would prefer to cancel your order for a full refund, or if you have any questions, please reply directly to this email or contact us at [Phone Number]. 

Thank you for your patience and understanding.

Best regards,

[Your Name/Company Name]  
[Contact Information]

***

### Option 2: Friendly & Casual (Best for e-commerce/retail)

**Subject:** Quick update on your [Company Name] order! 

Hi [Customer Name],
```
- **Rewritten Prompt:**
```text
Role: Senior Customer Success Manager at CloudShip.
Task: Write a 3-sentence apology email to enterprise customer Priya Nair regarding a 4-hour shipping API outage today.
Constraints: Acknowledge the root cause was resolved, offer a $50 service credit on the next invoice, keep an empathetic professional tone, and include no placeholders like [Name].
Output Format: Subject line followed by the email body.
```
- **Improved Output:**
```text
Subject: Update regarding today's CloudShip API outage and our sincere apologies

Dear Priya,

I sincerely apologize for the inconvenience and frustration caused by today's four-hour shipping API outage, which was triggered by an unexpected database synchronization failure that our engineering team has now fully resolved. To help make amends for the disruption to your operations, we have applied a $50 service credit to your upcoming invoice. Please know that we remain deeply committed to providing the reliable, enterprise-grade performance your business expects from CloudShip. 

Best regards,

Senior Customer Success Manager, CloudShip
```

### 2. Password Validator Function
- **Why the rewrite improves output:** Eliminates language ambiguity, defines an exact typed signature and return contract, enumerates concrete rules, and suppresses filler text.
- **Bad Prompt:** `make a function to check password`
- **Bad Output:**
```text
Here is a flexible and secure password validation function in Python. 

It checks for the most common security requirements: length, uppercase letters, lowercase letters, numbers, and special characters.

### Python Implementation

```python
import re


def check_password_strength(password):
    # Dictionary to keep track of validation results
    strength = {
        "length": len(password) >= 8,
        "uppercase": bool(re.search(r"[A-Z]", password)),
        "lowercase": bool(re.search(r"[a-z]", password)),
        "digit": bool(re.search(r"\d", password)),
        "special_char": bool(re.search(r"[!@#$%^&*(),.?\":{}|<>]", password)),
    }

    # Check if all conditions are met
    is_valid = all(strength.values())

    return is_valid, strength


# --- Example Usage ---
pwd_to_test = "Secure
```
- **Rewritten Prompt:**
```text
Write a Python 3.12 function `validate_password(password: str) -> tuple[bool, list[str]]` that checks: (1) length >= 12, (2) at least one uppercase letter, (3) one lowercase letter, (4) one digit, (5) one special character from '!@#$%^&*'. Return `(True, [])` if valid, or `(False, reasons)` listing every failed rule. Include a concise docstring and no extra prose.
```
- **Improved Output:**
```text
```python
def validate_password(password: str) -> tuple[bool, list[str]]:
    """Validates a password against length, case, digit, and special character rules."""
    reasons = []
    
    if len(password) < 12:
        reasons.append("Password must be at least 12 characters long.")
    if not any(c.isupper() for c in password):
        reasons.append("Password must contain at least one uppercase letter.")
    if not any(c.islower() for c in password):
        reasons.append("Password must contain at least one lowercase letter.")
    if not any(c.isdigit() for c in password):
        reasons.append("Password must contain at least one digit.")
    if not any(c in "!@#$%^&*" for c in password):
        reasons.append("Password must contain at least one special character from '!@#$%^&*'.")
        
    return (len(reasons) == 0, reasons)
```
```

### 3. Invoice Data Extraction
- **Why the rewrite improves output:** Removes conflicting format instructions ('table or json idk'), defines exact keys, types, and null-handling for missing values.
- **Bad Prompt:** `get all important info from this invoice quickly maybe table or json idk: 'Invoice #991, Date: 2026-11-10, Vendor: Acme Cloud, Amount: $420.50, Tax: $32.10'`
- **Bad Output:**
```text
Here is the information in a clean JSON format:

```json
{
  "invoice_number": "991",
  "date": "2026-11-10",
  "vendor": "Acme Cloud",
  "amount": "$420.50",
  "tax": "$32.10"
}
```

And as a table:

| Field | Details |
| :--- | :--- |
| **Invoice #** | 991 |
| **Date** | 2026-11-10 |
| **Vendor** | Acme Cloud |
| **Amount** | $420.50 |
| **Tax** | $32.10 |
```
- **Rewritten Prompt:**
```text
Extract invoice fields from the text below into a single valid JSON object with exact keys: `invoice_id` (string), `date` (YYYY-MM-DD string), `vendor` (string), `total_usd` (float), `tax_usd` (float), and `po_number` (string or null if missing). Output JSON only.
Text: 'Invoice #991, Date: 2026-11-10, Vendor: Acme Cloud, Amount: $420.50, Tax: $32.10'
```
- **Improved Output:**
```text
{
  "invoice_id": "991",
  "date": "2026-11-10",
  "vendor": "Acme Cloud",
  "total_usd": 420.50,
  "tax_usd": 32.10,
  "po_number": null
}
```
