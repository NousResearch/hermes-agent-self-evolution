//! Rubric judge backed by an injected inference client.

use hermes_evolve_gates::{GatesError, JudgeAdapter, JudgeRequest, JudgeResult, RubricJudge};
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest};

/// Judge instruction text used for every rubric evaluation.
const JUDGE_INSTRUCTION: &str = "Evaluate an agent's response against an expected-behavior rubric.\n\nScore the response on three dimensions (0.0 to 1.0 each):\n1. correctness: Did the response correctly address the task?\n2. procedure_following: Did it take the approach the rubric expects?\n3. conciseness: Was it appropriately concise without omitting important info?\n\nThen give specific, actionable feedback: what the response got wrong or\nmissed relative to the rubric, phrased so the agent's instructions could be\nrevised to fix it. Judge the response only against the task and rubric.";

/// XML wire contract appended to the judge instruction.
const XML_OUTPUT_CONTRACT: &str = "Return exactly the four fields below. Introduce each field once with its marker, place the value after the marker, and put nothing after the last field:\n\n[[ ## correctness ## ]]\n[[ ## procedure_following ## ]]\n[[ ## conciseness ## ]]\n[[ ## feedback ## ]]";

/// JSON wire contract appended to the judge instruction.
const JSON_OUTPUT_CONTRACT: &str = "Return exactly one JSON object with exactly these four keys and put nothing after it:\n\n{\"correctness\": \"<0.0-1.0>\", \"procedure_following\": \"<0.0-1.0>\", \"conciseness\": \"<0.0-1.0>\", \"feedback\": \"<text>\"}";

/// Rubric judge that requests one completion from an injected client.
pub struct ClientJudge<C: LlmClient> {
    client: C,
    model: String,
    adapter: JudgeAdapter,
}

impl<C: LlmClient> ClientJudge<C> {
    /// Bind a client, model identifier, and wire adapter.
    pub fn new(client: C, model: impl Into<String>, adapter: JudgeAdapter) -> Self {
        Self {
            client,
            model: model.into(),
            adapter,
        }
    }

    /// Return the bound client.
    pub fn client(&self) -> &C {
        &self.client
    }

    /// Return the configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Return the wire adapter used to parse completions.
    pub fn adapter(&self) -> JudgeAdapter {
        self.adapter
    }

    /// Compose the instruction and the adapter-specific output contract.
    fn system_prompt(&self) -> String {
        let contract = match self.adapter {
            JudgeAdapter::Xml => XML_OUTPUT_CONTRACT,
            JudgeAdapter::Json => JSON_OUTPUT_CONTRACT,
        };
        format!("{JUDGE_INSTRUCTION}\n\n{contract}")
    }
}

impl<C: LlmClient> RubricJudge for ClientJudge<C> {
    fn evaluate(&self, request: &JudgeRequest<'_>) -> Result<JudgeResult, GatesError> {
        let messages = vec![
            ChatMessage::system(self.system_prompt()),
            ChatMessage::user(user_prompt(request)),
        ];
        let llm_request = LlmRequest::new(self.model.clone(), messages).with_temperature(0.0);
        let response = self
            .client
            .complete(&llm_request)
            .map_err(|error| map_lm_error(&error))?;
        response
            .check_complete()
            .map_err(|error| map_lm_error(&error))?;
        self.adapter.parse(&response.text)
    }
}

/// Map inference failures without copying completion text into the message.
fn map_lm_error(error: &LmError) -> GatesError {
    match error {
        LmError::BudgetExhausted { .. } => GatesError::BudgetExhausted(error.to_string()),
        _ => GatesError::Runtime(error.kind().to_owned()),
    }
}

/// Render the three judge inputs under their field names.
fn user_prompt(request: &JudgeRequest<'_>) -> String {
    let task_input = request.task_input;
    let expected_behavior = request.expected_behavior;
    let agent_output = request.agent_output;
    format!(
        "task_input:\n{task_input}\n\nexpected_behavior:\n{expected_behavior}\n\nagent_output:\n{agent_output}"
    )
}
