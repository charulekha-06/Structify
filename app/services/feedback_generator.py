import csv
import io
import json
from datetime import datetime, timezone
import pandas as pd
from app.models.schemas import FeedbackInput


class FeedbackGeneratorService:
    """Service to compile validation outcomes into JSON, CSV, Excel, and human-readable Markdown audits."""

    @staticmethod
    def generate_json_report(input_data: FeedbackInput) -> str:
        """Generates pretty-printed JSON representation of the validation audit feedback."""
        report_dict = input_data.model_dump()
        report_dict["timestamp"] = datetime.now(timezone.utc).isoformat()
        return json.dumps(report_dict, indent=2)

    @staticmethod
    def generate_csv_report(input_data: FeedbackInput) -> str:
        """Generates a structured CSV table containing extraction metrics, errors, warnings, and suggestions."""
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write Title and Timestamp
        writer.writerow(["FEEDBACK REPORT AUDIT"])
        writer.writerow(["Timestamp", datetime.now(timezone.utc).isoformat()])
        writer.writerow([])
        
        # Write Summary Metrics Section
        writer.writerow(["Summary Metrics", "Value"])
        writer.writerow(["Processing Time (sec)", input_data.processing_time_sec])
        writer.writerow(["Pages Processed", input_data.pages_processed])
        writer.writerow(["Rows Processed", input_data.rows_processed])
        writer.writerow(["Extraction Accuracy (%)", input_data.extraction_accuracy])
        writer.writerow(["Validation Status", input_data.validation_summary.get("status", "N/A")])
        writer.writerow([])
        
        # Write Issues Section
        writer.writerow(["Issue/Feedback Type", "Message", "Severity"])
        for err in input_data.errors:
            writer.writerow(["Error", err, "High (Blocking)"])
        for warn in input_data.warnings:
            writer.writerow(["Warning", warn, "Medium (Non-Blocking)"])
        for sug in input_data.suggestions:
            writer.writerow(["Suggestion", sug, "Low (Actionable)"])
            
        return output.getvalue()

    @staticmethod
    def generate_excel_report(input_data: FeedbackInput) -> bytes:
        """
        Generates a multi-sheet Excel (.xlsx) file:
        - Sheet 1: 'Summary' (Processing metrics, counts, accuracy)
        - Sheet 2: 'Issues & Suggestions' (Tabular error, warning, and recommendation entries)
        """
        summary_data = [
            {"Metric": "Timestamp (UTC)", "Value": datetime.now(timezone.utc).isoformat()},
            {"Metric": "Processing Time (seconds)", "Value": input_data.processing_time_sec},
            {"Metric": "Pages Processed", "Value": input_data.pages_processed},
            {"Metric": "Rows Processed", "Value": input_data.rows_processed},
            {"Metric": "Extraction Accuracy (%)", "Value": input_data.extraction_accuracy},
            {"Metric": "Validation Status", "Value": input_data.validation_summary.get("status", "N/A")}
        ]
        summary_df = pd.DataFrame(summary_data)
        
        issues_list = []
        for err in input_data.errors:
            issues_list.append({"Type": "Error", "Description": err, "Severity": "High (Blocking)"})
        for warn in input_data.warnings:
            issues_list.append({"Type": "Warning", "Description": warn, "Severity": "Medium (Non-Blocking)"})
        for sug in input_data.suggestions:
            issues_list.append({"Type": "Suggestion", "Description": sug, "Severity": "Low (Actionable)"})
            
        issues_df = pd.DataFrame(issues_list) if issues_list else pd.DataFrame(columns=["Type", "Description", "Severity"])
        
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Summary", index=False)
            issues_df.to_excel(writer, sheet_name="Issues & Suggestions", index=False)
            
        return excel_buffer.getvalue()

    @staticmethod
    def generate_markdown_report(input_data: FeedbackInput) -> str:
        """Generates a beautifully structured human-readable Markdown validation report."""
        status = input_data.validation_summary.get("status", "FAILED")
        status_color = "🟢 SUCCESS" if status == "SUCCESS" else "🔴 FAILED"
        
        md = []
        md.append(f"# Document Extraction Quality Audit Report")
        md.append(f"- **Generated At (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
        md.append(f"- **Overall Audit Status**: **{status_color}**")
        md.append("")
        
        md.append("## 📊 Summary Performance Metrics")
        md.append("| Metric | Value |")
        md.append("|:---|:---|")
        md.append(f"| **Processing Time** | {input_data.processing_time_sec} seconds |")
        md.append(f"| **Pages Ingested** | {input_data.pages_processed} |")
        md.append(f"| **Line Items/Rows Audited** | {input_data.rows_processed} |")
        md.append(f"| **Extraction Accuracy Score** | **{input_data.extraction_accuracy}%** |")
        md.append("")
        
        # Errors Section
        md.append("## 🚨 Blocking Errors")
        if input_data.errors:
            for idx, err in enumerate(input_data.errors):
                md.append(f"{idx + 1}. **[Error]** {err}")
        else:
            md.append("*No blocking validation errors detected.*")
        md.append("")
        
        # Warnings Section
        md.append("## ⚠️ Warnings & Notifications")
        if input_data.warnings:
            for idx, warn in enumerate(input_data.warnings):
                md.append(f"{idx + 1}. **[Warning]** {warn}")
        else:
            md.append("*No non-blocking warning alerts reported.*")
        md.append("")
        
        # Suggestions Section
        md.append("## 💡 Actionable Suggestions & Resolutions")
        if input_data.suggestions:
            for idx, sug in enumerate(input_data.suggestions):
                md.append(f"- {sug}")
        else:
            md.append("*No validation suggestions required.*")
            
        return "\n".join(md)
