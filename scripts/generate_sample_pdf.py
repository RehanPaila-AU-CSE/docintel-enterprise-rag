#!/usr/bin/env python3
"""
Sample PDF Document Generator
==============================
Generates a realistic multi-page Enterprise Cloud Security & Compliance
Policy PDF for testing the DocIntel RAG system.
"""

import os
import sys

def generate_sample_pdf(output_path: str = "sample_enterprise_policy.pdf"):
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Title"],
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=14,
        )
        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#0f766e"),
            spaceBefore=12,
            spaceAfter=8,
        )
        body_style = ParagraphStyle(
            "DocBody",
            parent=styles["Normal"],
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#334155"),
            spaceAfter=10,
        )

        story = []

        # PAGE 1: Corporate Security Overview & Encryption Standards
        story.append(Paragraph("Enterprise Cloud Security & Data Governance Policy", title_style))
        story.append(Paragraph("Document Version: 4.2 | Classification: Confidential | Effective Date: Q1 2026", body_style))
        story.append(Spacer(1, 10))

        story.append(Paragraph("1. Purpose and Scope", heading_style))
        story.append(
            Paragraph(
                "This document establishes mandatory architectural standards and operational requirements "
                "for all cloud infrastructure, microservices, and databases managed across corporate divisions. "
                "Compliance is strictly enforced via automated continuous security posture audits.",
                body_style,
            )
        )

        story.append(Paragraph("2. Encryption Standards at Rest and in Transit", heading_style))
        story.append(
            Paragraph(
                "All persistent data stores, including relational databases, vector embeddings, and object storage buckets, "
                "must utilize AES-256 encryption at rest. Keys must be rotated every 90 days using an enterprise Key Management Service (KMS). "
                "Data in transit across public networks or between microservice VPCs must mandate TLS 1.3 encryption. "
                "Legacy protocols such as TLS 1.0, TLS 1.1, and SSLv3 are strictly blocked at the ingress gateway level.",
                body_style,
            )
        )
        story.append(
            Paragraph(
                "Vector database collections storing latent document embeddings are classified under Tier-1 Sensitive Data. "
                "Customer identifiers and raw embedding vectors must be isolated using tenant-scoped namespaces and hardware security module (HSM) keys.",
                body_style,
            )
        )

        # PAGE 2: Access Control & Incident Response
        story.append(PageBreak())
        story.append(Paragraph("3. Identity, Authentication, and Access Control (IAM)", heading_style))
        story.append(
            Paragraph(
                "Zero Trust Architecture (ZTA) principles apply to all internal engineering tools and staging portals. "
                "All employees and contractors must authenticate using FIDO2 hardware security keys (e.g. YubiKey) for Multi-Factor Authentication (MFA). "
                "SMS-based OTP is explicitly prohibited due to susceptibility to SIM-swapping vulnerabilities.",
                body_style,
            )
        )
        story.append(
            Paragraph(
                "Privileged access to production Kubernetes clusters and vector indices requires Just-In-Time (JIT) elevation "
                "with a maximum session time-to-live (TTL) of 4 hours. Elevation requests must be approved by two designated security leads.",
                body_style,
            )
        )

        story.append(Paragraph("4. Security Incident Response Protocol (SIRT)", heading_style))
        story.append(
            Paragraph(
                "In the event of a suspected vector poisoning, data exfiltration, or credential compromise, "
                "the Security Incident Response Team (SIRT) must be alerted via the emergency pager within 15 minutes. "
                "Severity-1 (P1) incidents require automated isolation of affected compute nodes within 5 minutes of anomaly detection.",
                body_style,
            )
        )
        story.append(
            Paragraph(
                "External regulatory notification (e.g. GDPR, CCPA, SEC cyber disclosures) must be completed within 72 hours of incident confirmation. "
                "Post-mortem reports with root cause analysis (RCA) must be finalized within 5 business days.",
                body_style,
            )
        )

        # PAGE 3: Data Retention, Disposal & Model Grounding
        story.append(PageBreak())
        story.append(Paragraph("5. Data Retention, Archival, and Disposal", heading_style))
        story.append(
            Paragraph(
                "Customer uploaded documentation processed by Retrieval-Augmented Generation (RAG) pipelines must adhere to strict ephemeral lifecycle rules. "
                "Raw temporary files must be purged from staging volumes immediately following vector chunking and indexing.",
                body_style,
            )
        )
        story.append(
            Paragraph(
                "Indexed vector embeddings and chunk metadata must be automatically decommissioned after 30 days of inactivity "
                "unless an explicit legal hold or enterprise archival policy applies. "
                "Cryptographic shredding with DoD 5220.22-M wiping standards is required for decommissioned NVMe storage drives.",
                body_style,
            )
        )

        story.append(Paragraph("6. AI Safety, Model Grounding, and Hallucination Controls", heading_style))
        story.append(
            Paragraph(
                "Enterprise AI assistants integrating Large Language Models (LLMs) like Gemini 2.5 Flash must operate with strict context grounding. "
                "Assistants are explicitly prohibited from inferring or extrapolating corporate policies beyond provided context blocks. "
                "When queried regarding unverified guidelines, the model must return the standardized disclaimer: "
                "'I cannot find that information in the provided document.' All responses must cite exact page numbers and document versions.",
                body_style,
            )
        )

        doc.build(story)
        print(f"[SUCCESS] Sample PDF generated at: {os.path.abspath(output_path)}")
        return output_path

    except ImportError:
        print("[WARNING] reportlab not installed yet. Generating plain text PDF alternative if needed.")
        return None

if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "sample_enterprise_policy.pdf"
    generate_sample_pdf(out_file)
