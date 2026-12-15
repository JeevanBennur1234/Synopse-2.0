import { render, screen, fireEvent } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { Verification } from "../components/Verification";

it("keeps unresolved evidence visible at low risk and locates the right page", () => {
  const onLocate = vi.fn();
  render(<Verification onLocate={onLocate} result={{
    risk_level: "low", verification_coverage: 0.5, manual_review_reasons: ["Check SGST"],
    fields: { sgst: ["900,00"] },
    field_locations: { sgst: [{ value:"900,00", bbox:[12,20,45,18], page:1, confidence:0.46,
      status:"ambiguous", alternatives:["900.00"] }] },
  }}/>);
  expect(screen.getByText("Check SGST")).toBeVisible();
  expect(screen.getByText("50% coverage")).toBeVisible();
  fireEvent.click(screen.getByText("Fields"));
  expect(screen.getByText(/Alternatives/)).toHaveTextContent("900.00");
  fireEvent.click(screen.getByText("900,00"));
  expect(onLocate).toHaveBeenCalledWith({page:1,x:12,y:20,w:45,h:18});
});

it("keeps rows distinct, preserves zero and shows page-specific text", () => {
  const row = {description:"Service", unit_price:"0", quantity:"1", amount:"0", page:0};
  render(<Verification result={{line_items:[row,row], table_status:"partial"}}
    page={{page:1, text:"Second sheet", engines_used:["tesseract","paddle"]}}/>);
  fireEvent.click(screen.getByText("Items"));
  expect(screen.getAllByText("Service")).toHaveLength(2);
  expect(screen.getAllByText("0")).toHaveLength(4);
  expect(screen.getByText(/partial/)).toBeVisible();
  fireEvent.click(screen.getByText("Text"));
  expect(screen.getByText("Second sheet")).toBeVisible();
});

it("does not invent rows or coverage for older reports", () => {
  render(<Verification result={{}}/>);
  expect(screen.getByText("Unavailable coverage")).toBeVisible();
  fireEvent.click(screen.getByText("Items"));
  expect(screen.getByText(/No item rows/)).toBeVisible();
});