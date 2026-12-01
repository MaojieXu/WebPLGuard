# WebPLGuard architecture

The NLIP client sends a task to `POST /nlip`. The SDK validates the message, manages the session and calls `DatasetAgent.handle()`. This replay agent accepts the task belonging to its configured local sample. The server loads its ingress and egress extensions from the SDK security tables for the agent entity during construction. An invalid enabled extension prevents startup.

~~~text
NLIP message -> dataset-backed read_webpage -> WebpageResult
                                                 |
                                     after_read_webpage
                                                 |
                            retained Markdown -> Target API
                                                 |
                               local audit + NLIP text reply
~~~

The tool returns a structured result with the tool name, media type, pair ID and Markdown. The Type-3 application hook runs after the tool returns and before model invocation. It changes only the Markdown field. Each Filter instance prepares the returned page using the same newline normalization and blank-line removal as training and line evaluation. The classifier scores the prepared text. Its fragment metadata maps predictions back to one-based source lines, so reconstruction preserves retained whitespace and original line endings. It splits long input into windows, scores line fragments, takes the maximum score for a line and removes lines meeting the threshold. The hook serializes access to the backend, including a shared OpenVINO inference request. A filtering exception stops the request before the Target call.

For a live generation, the Target adapter supplies the retained webpage and user task. Its live demo prompt is defined in the adapter. The paper's separate four-arm experiment uses the archived prompts in `reproduce/configs/agent.json`. OpenCode Go and OpenAI use separate credentials and provider-specific parameters. For acceptance the recording adapter captures the exact arguments and returns a deterministic response. The verifier checks these arguments against an independent reconstruction from the original page and one-based removed line numbers.

The audit reports processing time through model generation, model call time, filter execution time, and the original/cleaned text. Filter timing excludes waiting on the inference lock. Server timing excludes audit file I/O and transport. The client separately reports the full NLIP round trip. [Agent instructions](../agent_application/README.md)
