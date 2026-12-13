# vhs tape for rag-eval-lab. Record with:  vhs demo/demo.tape
# Produces demo.gif: a real, keyless CLI session (search, cited answer, abstention, eval gate).
# Light theme on purpose. Run from the repo root so `uv run` finds the project.

Output demo/demo.gif

Require uv

Set Shell "bash"
Set FontSize 18
Set Width 1220
Set Height 500
Set Padding 24
Set TypingSpeed 35ms
Set Theme { "name": "rag-eval-light", "background": "#fbf7ef", "foreground": "#2b2b2b", "cursor": "#2b2b2b", "selection": "#dfe7f2", "black": "#2b2b2b", "red": "#b4252a", "green": "#2e7d32", "yellow": "#9a6a00", "blue": "#1565c0", "magenta": "#8e24aa", "cyan": "#00838f", "white": "#e8e8e8", "brightBlack": "#6b6b6b", "brightRed": "#b4252a", "brightGreen": "#2e7d32", "brightYellow": "#9a6a00", "brightBlue": "#1565c0", "brightMagenta": "#8e24aa", "brightCyan": "#00838f", "brightWhite": "#ffffff" }

Hide
Type "clear" Enter
Show

Sleep 500ms
Type "# search: the acme tenant, dense vectors find the right article from different words"
Enter
Type "uv run raglab search acme 'my secret key leaked, make a new one' --retriever vector"
Enter
Sleep 3500ms

Type "# answer: grounded and cited, drawn from the top-1 document"
Enter
Type "uv run raglab answer acme 'can I get my money back for the unused year'"
Enter
Sleep 3500ms

Type "# off-topic: it abstains instead of inventing an answer"
Enter
Type "uv run raglab answer acme 'what is the capital of France'"
Enter
Sleep 3500ms

Type "# the CI gate: fails the build if retrieval quality drops below the committed floor"
Enter
Type "uv run raglab eval --retriever vector --check"
Enter
Sleep 4000ms

Sleep 1500ms
