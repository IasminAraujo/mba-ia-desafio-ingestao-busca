
from search import search_prompt
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


def main():
    while True:
        question = input("\nDigite sua pergunta (ou 'sair' para encerrar): ")

        if question.lower() == "sair":
            print("Encerrando o chat...")
            break

        if not question.strip():
            continue

        prompt = search_prompt(question)
        response = llm.invoke(prompt)

        print("\nResposta:")
        print(response.content)


if __name__ == "__main__":
    main()
