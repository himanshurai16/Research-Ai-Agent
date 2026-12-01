
import os
import re
import time

from dotenv import load_dotenv
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


# Load API keys
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GOOGLE_API_KEY or not TAVILY_API_KEY:
    raise ValueError("API keys missing. Check your .env file.")


# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GOOGLE_API_KEY
)


# Initialize Tavily Search
search = TavilySearch(
    max_results=5,
    tavily_api_key=TAVILY_API_KEY
)


# Generate PDF Report
def save_report_pdf(topic, report):

    filename = re.sub(r'[\\/*?:"<>|]', "", topic)
    filename = filename.replace(" ", "_")[:60] + ".pdf"

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    content = []

    content.append(
        Paragraph("AI RESEARCH REPORT", styles["Title"])
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(f"Research Topic: {topic}", styles["Heading2"])
    )

    content.append(Spacer(1, 20))

    # Convert report into string
    if isinstance(report, list):
        report = "\n".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in report
        )

    if not isinstance(report, str):
        report = str(report)

    # Add report content
    for line in report.split("\n"):

        line = line.strip()

        if line:

            safe_line = (
                line.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            content.append(
                Paragraph(safe_line, styles["BodyText"])
            )

            content.append(Spacer(1, 8))

    doc.build(content)

    print("\nPDF generated successfully!")
    print(f"File Name: {filename}")


# Research Function
def research_topic(topic):

    print("\nSearching the web using Tavily...")

    results = search.invoke({
        "query": topic
    })

    print("\nWeb search completed!")

    prompt = f"""
    You are an expert AI Research Assistant.

    Research Topic: {topic}

    Web Search Results:
    {results}

    Prepare a detailed and structured research report.

    Include these sections:

    1. Introduction
    2. Key Findings
    3. Detailed Explanation
    4. Real World Applications
    5. Advantages
    6. Disadvantages
    7. Future Scope
    8. Conclusion
    9. Sources with URLs

    Instructions:
    - Use simple and clear English.
    - Explain concepts properly.
    - Use headings.
    - Avoid unsupported information.
    - Use the provided search results as your research basis.
    """

    print("\nAnalyzing information with Gemini...")

    # Retry if Gemini is temporarily unavailable
    for attempt in range(3):

        try:

            response = llm.invoke(prompt)

            return response.content

        except Exception as error:

            print(f"\nAttempt {attempt + 1} failed.")
            print(error)

            if attempt < 2:

                print("\nRetrying after 10 seconds...")
                time.sleep(10)

            else:

                print("\nGemini is currently unavailable.")
                raise


# Main Program
if __name__ == "__main__":

    print("\n================================")
    print("       AI RESEARCH ASSISTANT")
    print("================================")

    topic = input("\nEnter your research topic: ").strip()

    if not topic:

        print("Please enter a valid research topic.")

    else:

        try:

            report = research_topic(topic)

            print("\n================================")
            print("          RESEARCH REPORT")
            print("================================\n")

            if isinstance(report, list):

                for item in report:

                    if isinstance(item, dict):
                        print(item.get("text", ""))
                    else:
                        print(item)

            else:
                print(report)

            # Save PDF
            save_report_pdf(topic, report)

            print("\nResearch completed successfully!")

        except Exception as error:

            print("\nSomething went wrong.")
            print("Error:", error)
