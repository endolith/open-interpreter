import contextlib
from concurrent.futures import ThreadPoolExecutor

import tiktoken

from ...llm.llm import _plain_text_request_context
from ...render_message import render_message


def split_into_chunks(text, tokens, llm, overlap):
    """Split text into token-sized windows that overlap by ``overlap`` tokens.

    ``overlap`` must be smaller than the window size: both branches advance by
    ``tokens - overlap`` (or ``tokens * 4 - overlap`` for the character
    fallback), so an overlap at or above the window yields no progress. Reject
    it up front instead of returning an empty list, which callers would read as
    "there was no text to summarize".
    """
    if overlap >= tokens:
        raise ValueError(
            f"overlap ({overlap}) must be less than tokens ({tokens})"
        )
    try:
        encoding = tiktoken.encoding_for_model(llm.model)
        tokenized_text = encoding.encode(text)
        chunks = []
        for i in range(0, len(tokenized_text), tokens - overlap):
            chunk = encoding.decode(tokenized_text[i : i + tokens])
            chunks.append(chunk)
    except Exception:
        chunks = []
        for i in range(0, len(text), tokens * 4 - overlap):
            chunk = text[i : i + tokens * 4]
            chunks.append(chunk)
    return chunks


def chunk_responses(responses, tokens, llm):
    try:
        encoding = tiktoken.encoding_for_model(llm.model)
        chunked_responses = []
        current_chunk = ""
        current_tokens = 0

        for response in responses:
            tokenized_response = encoding.encode(response)
            new_tokens = current_tokens + len(tokenized_response)

            # If the new token count exceeds the limit, handle the current chunk
            if new_tokens > tokens:
                # If current chunk is empty or response alone exceeds limit, add response as standalone
                if current_tokens == 0 or len(tokenized_response) > tokens:
                    chunked_responses.append(response)
                else:
                    chunked_responses.append(current_chunk)
                    current_chunk = response
                    current_tokens = len(tokenized_response)
                continue

            # Add response to the current chunk
            current_chunk += "\n\n" + response if current_chunk else response
            current_tokens = new_tokens

        # Add remaining chunk if not empty
        if current_chunk:
            chunked_responses.append(current_chunk)
    except Exception:
        chunked_responses = []
        current_chunk = ""
        current_chars = 0

        for response in responses:
            new_chars = current_chars + len(response)

            # If the new char count exceeds the limit, handle the current chunk
            if new_chars > tokens * 4:
                # If current chunk is empty or response alone exceeds limit, add response as standalone
                if current_chars == 0 or len(response) > tokens * 4:
                    chunked_responses.append(response)
                else:
                    chunked_responses.append(current_chunk)
                    current_chunk = response
                    current_chars = len(response)
                continue

            # Add response to the current chunk
            current_chunk += "\n\n" + response if current_chunk else response
            current_chars = new_chars

        # Add remaining chunk if not empty
        if current_chunk:
            chunked_responses.append(current_chunk)
    return chunked_responses


def fast_llm(llm, system_message, user_message):
    """Summarize one chunk without mutating the interpreter's chat state.

    Summary workers run in parallel, so swapping ``interpreter.messages`` and
    calling the shared chat stream would make concurrent workers reject one
    another. Pass an independent transcript straight to the LLM layer instead.
    The system prompt is already assembled and rendered by the caller so
    template expressions never execute inside a worker thread.
    """
    messages = [
        {"role": "system", "type": "message", "content": system_message},
        {"role": "user", "type": "message", "content": user_message},
    ]
    with _plain_text_request_context():
        stream = llm.run(messages)
        if stream is False:
            raise RuntimeError(
                "Summary request was not dispatched because the selected model "
                "changed; retry the request."
            )
        iterator = iter(stream)
        response = []
        while True:
            try:
                response.append(next(iterator))
            except StopIteration as stop:
                if stop.value is False:
                    raise RuntimeError(
                        "Summary request was not dispatched because the selected "
                        "model changed; retry the request."
                    )
                break
    return "".join(
        chunk.get("content") or ""
        for chunk in response
        if chunk.get("type") in ("message", "code")
    )


def query_map_chunks(chunks, llm, query):
    """Query the chunks of text using query_chunk_map."""
    with ThreadPoolExecutor() as executor:
        responses = list(
            executor.map(lambda chunk: fast_llm(llm, query, chunk), chunks)
        )
    return responses


def query_reduce_chunks(responses, llm, chunk_size, query):
    """Reduce query responses to a single answer.

    Each pass groups the responses into chunks that fit the model and
    summarizes each chunk, so the list shrinks until one answer is left.
    """
    while len(responses) > 1:
        chunks = chunk_responses(responses, chunk_size, llm)

        # Use multithreading to summarize each chunk simultaneously
        with ThreadPoolExecutor() as executor:
            summaries = list(
                executor.map(lambda chunk: fast_llm(llm, query, chunk), chunks)
            )

        if len(summaries) >= len(responses):
            # No progress: every response was already too large to share a
            # chunk, so repeating the pass would summarize the same shapes
            # forever. Merge what is left in one final call instead.
            return fast_llm(llm, query, "\n\n".join(summaries))

        responses = summaries

    return responses[0] if responses else None


class Ai:
    def __init__(self, computer):
        self.computer = computer

    def chat(self, text, base64=None):
        return self._chat(text, base64=base64)

    def _warm_up_ollama(self, auxiliary_title_request=False):
        """Send the fixed warm-up ping without exposing title conversion to callers."""
        from ...llm.llm import _ollama_warmup_ping_context

        with _ollama_warmup_ping_context():
            response, dispatched = self._chat(
                "ping",
                auxiliary_title_request=auxiliary_title_request,
                max_tokens=1,
                report_dispatched=True,
            )
        if not dispatched:
            return False
        return response if response else True

    def _chat(
        self,
        text,
        base64=None,
        *,
        auxiliary_title_request=False,
        max_tokens=None,
        report_dispatched=False,
    ):
        messages = [
            {
                "role": "system",
                "type": "message",
                "content": "You are a helpful AI assistant.",
            },
            {"role": "user", "type": "message", "content": text},
        ]
        if base64:
            messages.append(
                {"role": "user", "type": "image", "format": "base64", "content": base64}
            )
        response = ""
        run_kwargs = {}
        if max_tokens is not None:
            run_kwargs["max_tokens"] = max_tokens
        if auxiliary_title_request:
            from ...llm.llm import _auxiliary_title_request_context

            context = _auxiliary_title_request_context(announce=False)
        else:
            context = contextlib.nullcontext()
        dispatched = None
        with context:
            iterator = iter(self.computer.interpreter.llm.run(messages, **run_kwargs))
            try:
                while True:
                    chunk = next(iterator)
                    if "content" in chunk:
                        response += chunk.get("content")
            except StopIteration as stop:
                dispatched = stop.value
        if dispatched is None:
            # A mock or plain list iterator does not carry a generator return
            # value, but it did dispatch a request.
            dispatched = True
        if report_dispatched:
            return response, dispatched
        return response

        # Old way
        old_messages = self.computer.interpreter.llm.interpreter.messages
        old_system_message = self.computer.interpreter.llm.interpreter.system_message
        old_import_computer_api = self.computer.import_computer_api
        old_execution_instructions = (
            self.computer.interpreter.llm.execution_instructions
        )
        try:
            self.computer.interpreter.llm.interpreter.system_message = (
                "You are an AI assistant."
            )
            self.computer.interpreter.llm.interpreter.messages = []
            self.computer.import_computer_api = False
            self.computer.interpreter.llm.execution_instructions = ""

            response = self.computer.interpreter.llm.interpreter.chat(text)
        finally:
            self.computer.interpreter.llm.interpreter.messages = old_messages
            self.computer.interpreter.llm.interpreter.system_message = (
                old_system_message
            )
            self.computer.import_computer_api = old_import_computer_api
            self.computer.interpreter.llm.execution_instructions = (
                old_execution_instructions
            )

            return response[-1].get("content")

    def query(self, text, query, custom_reduce_query=None):
        interpreter = self.computer.interpreter
        custom_instructions = getattr(interpreter, "custom_instructions", "")

        def render_summary_prompt(prompt):
            if custom_instructions:
                prompt = f"{prompt}\n\n{custom_instructions}"
            return render_message(interpreter, prompt)

        rendered_query = render_summary_prompt(query)
        if custom_reduce_query is None or custom_reduce_query == query:
            reduction_query_pending = None
        else:
            reduction_query_pending = custom_reduce_query
        query = rendered_query

        chunk_size = 2000
        overlap = 50

        # Split the text into chunks
        chunks = split_into_chunks(
            text, chunk_size, self.computer.interpreter.llm, overlap
        )

        # (Map) Query each chunk
        responses = query_map_chunks(chunks, self.computer.interpreter.llm, query)
        if len(responses) <= 1:
            return responses[0] if responses else None

        # (Reduce) Compress the responses. Render the reduction template only
        # once mapping proves reduction is needed, and keep rendering on the
        # caller thread rather than inside the reduce worker threads.
        reduce_query = (
            rendered_query
            if reduction_query_pending is None
            else render_summary_prompt(reduction_query_pending)
        )
        response = query_reduce_chunks(
            responses, self.computer.interpreter.llm, chunk_size, reduce_query
        )

        return response

    def summarize(self, text):
        query = "You are a highly skilled AI trained in language comprehension and summarization. I would like you to read the following text and summarize it into a concise abstract paragraph. Aim to retain the most important points, providing a coherent and readable summary that could help a person understand the main points of the discussion without needing to read the entire text. Please avoid unnecessary details or tangential points."
        custom_reduce_query = "You are tasked with taking multiple summarized texts and merging them into one unified and concise summary. Maintain the core essence of the content and provide a clear and comprehensive summary that encapsulates all the main points from the individual summaries."
        return self.query(text, query, custom_reduce_query)
