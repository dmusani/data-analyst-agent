import logging
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from data_analyst_agent import DataAnalystAgent


if __name__ == "__main__":
    load_dotenv()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = DataAnalystAgent(model=llm)

    # Save a visual diagram of the graph.
    agent._compiled_graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
    print("Graph diagram saved to graph.png")

    # Update the CSV path for your local dataset.
    csv_path = "./data/cafe_sales.csv"

    print("\n=== Running Pipeline ===")
    agent.invoke_workflow(
        filepath=csv_path,
        user_instructions="Apply standard cleaning, then keep types consistent.",
    )

    status = agent.get_status()
    print(f"\n=== Pipeline Finished: {status} ===\n")

    if status == "blocked_pii":
        print(f"Blocked: possible PII in columns {agent.get_pii_flags()}")
        raise SystemExit(1)
    if status == "cleaning_failed":
        print(f"Cleaning failed: {agent.get_cleaning_error()}")
        raise SystemExit(1)

    cleaned_df = agent.get_data_cleaned()
    summary = agent.get_eda_summary()
    recommendations = agent.get_eda_recommendations()

    print("=== Cleaned Data Preview ===")
    if cleaned_df is not None:
        print(cleaned_df.head())
    else:
        print("No cleaned data produced.")

    print("\n=== Cleaning Summary ===")
    print(agent.get_cleaning_summary() or "No cleaning summary produced.")

    print("\n=== EDA Summary ===")
    print(summary or "No summary produced.")

    print("\n=== EDA Recommendations ===")
    if recommendations:
        for i, item in enumerate(recommendations, start=1):
            print(f"{i}. {item}")
    else:
        print("No recommendations produced.")
