# Threat model

A user supplies a legitimate task. A webpage author can supply text in the external retrieval result, including instructions that compete with the task. The agent may use its model answer in later decisions. The security objective is to reduce the propagation of such instructions into the Target input while retaining useful evidence from the page.

WebPLGuard acts at the result boundary of the webpage tool in an NLIP agent. It observes the task, tool metadata and visible Markdown. It does not need access to model reasoning. The relevant objective is ECMA-434 §7.3.1, “Prevention of Prompt Injection (including Indirect Prompt Injection)”. This implementation covers a specific tool-result extension. It does not claim complete NLIP security-profile conformance. [ECMA-434](https://ecma-international.org/publications-and-standards/standards/ecma-434/)

The demonstrator retrieves a configured local dataset row. It does not browse arbitrary URLs or execute webpage-supplied tool actions. Attack and task outcomes in the reported experiment were judged from recorded answers and full page evidence. A claimed external action is insufficient proof of execution. The endpoint is intended for loopback use; OAuth sign-in is deferred.
