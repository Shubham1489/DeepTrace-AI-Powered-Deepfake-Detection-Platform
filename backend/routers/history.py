"""
History router — list, view, delete past analyses.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.auth import get_current_user
from backend.models.database import get_db
from backend.models.user import User
from backend.models.analysis import Analysis
from backend.schemas import AnalysisResponse

router = APIRouter(prefix="/history", tags=["History"])


@router.get("", response_model=list[AnalysisResponse])
async def list_history(
    verdict: str | None = Query(None, description="Filter: REAL, FAKE, INCONCLUSIVE"),
    type: str | None = Query(None, description="Filter: image, video, webcam"),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get paginated analysis history for the authenticated user."""
    query = (
        select(Analysis)
        .where(Analysis.user_id == user.id)
        .order_by(desc(Analysis.created_at))
    )

    if verdict:
        query = query.where(Analysis.overall_verdict == verdict.upper())
    if type:
        query = query.where(Analysis.type == type.lower())

    query = query.offset((page - 1) * per_page).limit(per_page)

    result = await db.execute(query)
    analyses = result.scalars().all()
    return analyses


@router.get("/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(
    analysis_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get a single analysis by ID."""
    result = await db.execute(
        select(Analysis).where(
            Analysis.id == analysis_id,
            Analysis.user_id == user.id,
        )
    )
    analysis = result.scalar_one_or_none()

    if not analysis:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": "Analysis not found"},
        )

    return analysis


@router.delete("/{analysis_id}", status_code=204)
async def delete_analysis(
    analysis_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a specific analysis and its results."""
    result = await db.execute(
        select(Analysis).where(
            Analysis.id == analysis_id,
            Analysis.user_id == user.id,
        )
    )
    analysis = result.scalar_one_or_none()

    if not analysis:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": "Analysis not found"},
        )

    await db.delete(analysis)
    await db.commit()
