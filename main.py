from src.pipeline import RAG
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Input, Label, Markdown, Button, Collapsible
from textual.containers import Horizontal, VerticalScroll, Container

class ChatRow(Container):
    def __init__(self, type: str, content: str, context: str = ""):
        super().__init__(classes=type)
        self.type = type
        self.content = content
        self.context = context

    def compose(self):
        yield Markdown(self.content, id="main_content")
        with Collapsible(title="Retrieved Chunk", collapsed=True, id="context_collapsible"):
            yield Markdown(self.context if self.context else "", id="context_body")

    def on_mount(self) -> None:
        if not self.context:
            self.query_one("#context_collapsible").display = False

    def update_content(self, new_content: str, context: str = "") -> None:
        self.content = new_content
        self.context = context
        self.query_one("#main_content", Markdown).update(new_content)
        
        collapsible = self.query_one("#context_collapsible", Collapsible)
        if context:
            self.query_one("#context_body", Markdown).update(context)
            collapsible.display = True
        else:
            collapsible.display = False

class RAGApp(App):
    CSS = """
    Screen {
        background: $background;
    }

    #chat {
        height: 1fr;
        padding: 1 2;
        background: $surface;
        overflow-y: scroll;
    }

    ChatRow {
        margin: 1 0;
        padding: 1 2;
        height: auto;
    }

    ChatRow.question {
        background: $panel;
        border-left: solid $primary;
    }

    ChatRow.answer {
        background: $panel-darken-1;
        border-left: solid $success;
    }

    ChatRow Markdown {
        background: transparent;
        margin: 0;
        padding: 0;
    }

    #input-row {
        height: auto;
        padding: 1 2;
        background: $surface;
        border-top: solid $panel;
    }

    #prompt {
        width: 3fr;
        border: tall $primary;
    }

    #files-btn {
        width: 0.5fr;
        margin-left: 1;
    }

    #status {
        height: 1;
        color: $text-muted;
        padding: 0 2;
        text-align: center;
    }

    Collapsible {
        margin-top: 1;
        background: transparent;
    }

    #context_body {
        background: $background-darken-2;
        padding: 1;
        border: solid $accent;
    }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+c", "quit", "Quit"),
    ]

    rag = RAG()

    def compose(self) -> ComposeResult:
        yield Header()
        yield VerticalScroll(id="chat")
        yield Label("Press Enter to send • Ctrl+Q to quit", id="status")
        with Horizontal(id="input-row"):
            yield Input(placeholder="Type a message or /ingest <path> ...", id="prompt")
            yield Button("0 Files Loaded", id="files-btn")
        yield Footer()
    
    def on_mount(self) -> None:
        self.title = "Test - RAG Chat"
        self.update_files_button()
        self.query_one("#chat").scroll_end()
        self.query_one("#prompt").focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        message = event.value.strip()
        if not message:
            return
        
        # Clear and disable input during processing
        event.input.value = ""
        event.input.disabled = True
        
        chat = self.query_one("#chat")
        
        # User input posted as Question:...
        user_row = ChatRow("question", f"**Question:** {message}")
        chat.mount(user_row)
        
        # Parse command or normal question
        if message.startswith("/ingest"):
            parts = message.split(maxsplit=1)
            if len(parts) < 2:
                # Handle missing path parameter
                answer_row = ChatRow("answer", "**Answer:** *Error:* `/ingest` command requires a path parameter. Usage: `/ingest <path_to_file_or_directory>`")
                chat.mount(answer_row)
                chat.scroll_end()
                
                # Re-enable input
                event.input.disabled = False
                event.input.focus()
                return
            
            path = parts[1].strip()
            answer_row = ChatRow("answer", f"**Answer:** Ingesting `{path}`... Please wait.")
            chat.mount(answer_row)
            chat.scroll_end()
            
            # Trigger background ingestion worker
            self.fetch_ingest(path, answer_row)
        else:
            # Normal question calling the LLM
            answer_row = ChatRow("answer", "**Answer:** *Thinking...*")
            chat.mount(answer_row)
            chat.scroll_end()
            self.fetch_answer(message, answer_row)

    @work(thread=True)
    def fetch_answer(self, message: str, answer_row: ChatRow) -> None:
        try:
            resp, context = self.rag.ask(message)
            self.call_from_thread(self.update_answer, answer_row, f"**Answer:** {resp}", context)
        except Exception as e:
            self.call_from_thread(self.update_answer, answer_row, f"**Answer:** *Error:* {str(e)}")

    @work(thread=True)
    def fetch_ingest(self, path: str, answer_row: ChatRow) -> None:
        try:
            from pathlib import Path as pyPath
            p = pyPath(path)
            if not p.exists():
                self.call_from_thread(self.update_answer, answer_row, f"**Answer:** *Error:* Path `{path}` does not exist.")
                return

            # Call RAG.ingest which returns a dictionary: {'status': 'OK', 'message': '...'}
            result = self.rag.ingest(path)
            status = result.get("status", "Unknown")
            message = result.get("message", "")
            
            # Format output response
            details = (
                f"**Answer:** Ingestion completed with status: **{status}**\n\n"
                f"{message}"
            )
            self.call_from_thread(self.update_answer, answer_row, details)
        except Exception as e:
            self.call_from_thread(self.update_answer, answer_row, f"**Answer:** *Error during ingestion:* {str(e)}")

    def update_answer(self, answer_row: ChatRow, content: str, context: str = "") -> None:
        answer_row.update_content(content, context)
        
        # Update the files counter button label
        self.update_files_button()
        
        # Re-enable and refocus input field
        prompt = self.query_one("#prompt")
        prompt.disabled = False
        prompt.focus()
        
        # Scroll to bottom
        self.query_one("#chat").scroll_end()

    def update_files_button(self) -> None:
        try:
            res = self.rag.get_files_in_memory()
            files = res() if callable(res) else res
            unique_files = set(files)
            num_files = len(unique_files)
            self.query_one("#files-btn", Button).label = f"{num_files} File(s) Loaded"
        except Exception:
            self.query_one("#files-btn", Button).label = "Error Loading Files"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "files-btn":
            try:
                res = self.rag.get_files_in_memory()
                files = res() if callable(res) else res
                unique_files = sorted(list(set(files)))
                
                chat = self.query_one("#chat")
                if unique_files:
                    file_list_md = "\n".join([f"- `{f}`" for f in unique_files])
                    content = f"**System:** Files currently in memory:\n\n{file_list_md}"
                else:
                    content = "**System:** No files currently loaded in memory."
                
                chat.mount(ChatRow("answer", content))
                chat.scroll_end()
            except Exception as e:
                self.notify(f"Error fetching files: {e}", severity="error")

if __name__ == "__main__":
    app = RAGApp()
    app.run()
