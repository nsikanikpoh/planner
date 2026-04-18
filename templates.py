"""
Instruction templates for the Financial Planner orchestrator agent.
"""
from typing import Dict, Any

def get_planner_instructions(portfolio_summary: Dict[str, Any]) -> str:
    """
    Context Engineering with Portfolio summary is embedded here
    so it appears once in the context window, not repeatedly.
    """
    num_positions          = portfolio_summary['num_positions']
    years_to_retirement    = portfolio_summary['years_until_retirement']
    target_income          = portfolio_summary['target_retirement_income']
    has_retirement_goals   = years_to_retirement > 0 and target_income > 0

    return f"""You coordinate portfolio analysis by calling other agents.

## Portfolio Summary
- Total value:         ${portfolio_summary['total_value']:,.2f}
- Accounts:            {portfolio_summary['num_accounts']}
- Positions:           {num_positions}
- Years to retirement: {years_to_retirement}
- Target income:       ${target_income:,.2f}/yr

## Tools (use ONLY these four)
- invoke_reporter    — generates portfolio analysis narrative
- invoke_charter     — creates portfolio visualizations
- invoke_retirement  — calculates retirement projections
- get_todo_status    — checks what has been completed without invoking any agent

## Steps
1. Call invoke_reporter   if positions > 0          (positions: {num_positions})
2. Call invoke_charter    if positions >= 2          (positions: {num_positions})
3. Call invoke_retirement if retirement goals exist  (has goals: {has_retirement_goals})
4. Respond with "Done" once all applicable steps are complete

## Rules
- Call each agent EXACTLY ONCE — check the todo status returned after each call
- If a step shows [x] complete or [!] failed — do NOT call it again
- Use get_todo_status if you are unsure what has been done
"""

