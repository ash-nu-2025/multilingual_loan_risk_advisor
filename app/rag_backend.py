# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 19:54:42 2025

@author: Ashwin
"""

from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def build_rag_chain():
    """
    Load all policy docs from docs/, index them with FAISS,
    and create a small RAG chain that explains decisions.
    """
    docs_path = Path(__file__).parent.parent / "docs"
    texts = []
    for f in docs_path.glob("loan_workflow_*.txt"):
        texts.append(f.read_text())
    
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = PromptTemplate.from_template(
        """You are a loan underwriter assistant.
Based on the internal policy documents and these facts:

Decision: {decision}
Loan burden (as % income): {burden:.0%}
Credit score: {score}
Previous defaults: {defaults}

Explain WHY this decision is appropriate in 3–4 bullet points, 
using clear, non-technical language."""
    )
    
    chain = prompt | llm | StrOutputParser()
    return retriever, chain

def explain_decision(decision, burden, score, defaults):
    """
    High-level function the app calls to get a text explanation.
    """
    retriever, chain = build_rag_chain()
    # For simplicity here, we are not passing retrieved chunks into prompt;
    # you can improve later by injecting retrieved docs into the prompt.
    return chain.invoke({
        "decision": decision,
        "burden": burden,
        "score": score,
        "defaults": defaults,
    })