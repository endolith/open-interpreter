import re
from pathlib import Path
from .subprocess_language import SubprocessLanguage


class Ruby(SubprocessLanguage):
    file_extension = "rb"
    name = "Ruby"

    def __init__(self):
        super().__init__()
        self.start_cmd = ["irb"] 

    def preprocess_code(self, code):
        """
        Add active line markers
        Wrap in a tryCatch for better error handling 
        Add end of execution marker
        """
        return self.prepare_code(code)[0]

    def prepare_code(self, code):
        """Return processed Ruby code and how many echoed input lines to filter."""
        lines = code.split("\n")
        processed_lines = []

        for i, line in enumerate(lines, 1):
            # Add active line print
            processed_lines.append(f'puts "##active_line{i}##"')
            processed_lines.append(line)
        # Join lines to form the processed code
        processed_code = "\n".join(processed_lines)

        # Wrap in a tryCatch for error handling and add end of execution marker
        processed_code = f"""
begin
  {processed_code}
rescue => e
  puts "##execution_error##\\n" + e.message
ensure
  puts "##end_of_execution##\\n"
end
"""
        #print(processed_code)
        return processed_code, self.echoed_input_line_count(processed_code)

    def echoed_input_line_count(self, processed_code):
        """Return the number of echoed lines for a Ruby submission."""
        return len(processed_code.split("\n"))

    def line_postprocessor(self, line):
        if self._consume_echoed_input_line():
            return None
        if "nil" in line:
           return None
        return line

    def detect_active_line(self, line):
        if "##active_line" in line:
            return int(line.split("##active_line")[1].split("##")[0])
        return None

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line or "##execution_error##" in line