import json
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Pydantic schemas for structured extraction
class InvoiceItem(BaseModel):
    item_id: str = Field(description="SKU or product ID")
    description: str = Field(description="Item description")
    quantity: int = Field(description="Quantity purchased")
    unit_price: float = Field(description="Price per unit")
    total_amount: float = Field(description="Line total (quantity * unit_price)")

class InvoiceData(BaseModel):
    vendor_name: str = Field(description="Name of the billing vendor")
    invoice_number: str = Field(description="Unique invoice number identifier")
    invoice_date: str = Field(description="Billing date (YYYY-MM-DD)")
    subtotal: float = Field(description="Calculated sum of all items")
    tax_amount: float = Field(description="Assigned VAT or sales tax")
    grand_total: float = Field(description="Final total balance due")
    items: List[InvoiceItem] = Field(description="List of purchased products/services")

class FinancialAuditor:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
        self.parser = JsonOutputParser(pydantic_object=InvoiceData)
        
        # Build strict prompt for parsing
        self.prompt = ChatPromptTemplate.from_template(
            "Extract all structured financial parameters from this raw OCR text. Avoid hallucination.\n"
            "{format_instructions}\n"
            "Raw Text:\n{raw_text}"
        )
        
        self.chain = self.prompt | self.llm | self.parser

    def parse_pdf_invoice(self, ocr_text: str) -> InvoiceData:
        print("[AUDIT] Parsing unstructured OCR document data...")
        format_inst = self.parser.get_format_instructions()
        output = self.chain.invoke({"raw_text": ocr_text, "format_instructions": format_inst})
        return InvoiceData(**output)

    def reconcile_with_ledger(self, parsed_invoice: InvoiceData, ledger_records: List[dict]):
        print(f"[RECONCILE] Cross-referencing Invoice #{parsed_invoice.invoice_number} against ledger entries...")
        mismatch_found = False
        
        # 1. Audit Math Consistency
        calculated_subtotal = sum(item.quantity * item.unit_price for item in parsed_invoice.items)
        if abs(calculated_subtotal - parsed_invoice.subtotal) > 0.01:
            print(f"[ANOMALY] Mathematical error! Extracted subtotal {parsed_invoice.subtotal} doesn't match sum of items {calculated_subtotal}!")
            mismatch_found = True

        # 2. Match with ledger transactions
        matched_tx = None
        for record in ledger_records:
            if record["invoice_id"] == parsed_invoice.invoice_number:
                matched_tx = record
                break
                
        if not matched_tx:
            print(f"[ALERT] Double-Billing Risk: Invoice #{parsed_invoice.invoice_number} has no corresponding cleared bank ledger transaction!")
            mismatch_found = True
        else:
            if abs(matched_tx["amount"] - parsed_invoice.grand_total) > 0.01:
                print(f"[ANOMALY] Payment mismatch! Bank ledger cleared ${matched_tx['amount']} but invoice totals ${parsed_invoice.grand_total}!")
                mismatch_found = True
                
        if not mismatch_found:
            print("[SUCCESS] Reconciliation completed. Invoice matches bank deposit records perfectly.")

if __name__ == "__main__":
    auditor = FinancialAuditor()
    
    # Mock unstructured OCR data
    raw_ocr = """
    INVOICE - TECH SOLUTIONS INC
    Invoice #: INV-4820921  Date: 2026-05-18
    Client: Global Enterprise Corp
    
    Items:
    1. Cloud Consulting Hours (SKU: SV-04) - 10 units @ $150.00 each. Total: $1500.00
    2. Kubernetes Node Subscription (SKU: HW-99) - 1 unit @ $1250.00 each. Total: $1250.00
    
    Subtotal: $2750.00
    VAT (10%): $275.00
    Total Balance Due: $3025.00
    """
    
    # Mock DB ledger records
    mock_ledger = [
        {"invoice_id": "INV-4820921", "amount": 3025.00, "status": "CLEARED"}
    ]
    
    parsed = auditor.parse_pdf_invoice(raw_ocr)
    auditor.reconcile_with_ledger(parsed, mock_ledger)
