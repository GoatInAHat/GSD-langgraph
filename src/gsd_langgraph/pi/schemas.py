"""Parameter schemas of the ``gsd_*`` tools, as upstream declares them in ``bootstrap/db-tools.ts``.

Generated from the TypeBox declarations of the pinned upstream file: types, required fields and enums
are code (rewritten), and every ``description`` is a key into ``prompts/data/pi/tools.toml`` (X1), where
the upstream text lives with its source line.
"""

from __future__ import annotations

from typing import Any

SCHEMAS: dict[str, dict[str, Any]] = {
    "gsd_decision_save": {
        "type": "object",
        "required": ["scope", "decision", "choice", "rationale"],
        "properties": {
            "scope": {"type": "string", "description": "@gsd_decision_save.param.scope"},
            "decision": {"type": "string", "description": "@gsd_decision_save.param.decision"},
            "choice": {"type": "string", "description": "@gsd_decision_save.param.choice"},
            "rationale": {"type": "string", "description": "@gsd_decision_save.param.rationale"},
            "revisable": {"type": "string", "description": "@gsd_decision_save.param.revisable"},
            "when_context": {"type": "string", "description": "@gsd_decision_save.param.when_context"},
            "made_by": {
                "type": "string",
                "enum": ["human", "agent", "collaborative"],
                "description": "@gsd_decision_save.param.made_by",
            },
            "supersedes": {"type": "string", "description": "@gsd_decision_save.param.supersedes"},
            "impacts": {
                "type": "array",
                "description": "@gsd_decision_save.param.impacts",
                "items": {
                    "type": "object",
                    "required": ["kind"],
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["revalidates", "supersedes", "blocks"],
                            "description": "@gsd_decision_save.param.impacts[].kind",
                        },
                        "milestone_id": {
                            "type": "string",
                            "description": "@gsd_decision_save.param.impacts[].milestone_id",
                        },
                        "slice_id": {
                            "type": "string",
                            "description": "@gsd_decision_save.param.impacts[].slice_id",
                        },
                        "task_id": {
                            "type": "string",
                            "description": "@gsd_decision_save.param.impacts[].task_id",
                        },
                        "scope": {
                            "type": "string",
                            "description": "@gsd_decision_save.param.impacts[].scope",
                        },
                        "note": {"type": "string", "description": "@gsd_decision_save.param.impacts[].note"},
                    },
                },
            },
        },
    },
    "gsd_requirement_update": {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "string", "description": "@gsd_requirement_update.param.id"},
            "status": {"type": "string", "description": "@gsd_requirement_update.param.status"},
            "validation": {"type": "string", "description": "@gsd_requirement_update.param.validation"},
            "notes": {"type": "string", "description": "@gsd_requirement_update.param.notes"},
            "description": {"type": "string", "description": "@gsd_requirement_update.param.description"},
            "primary_owner": {"type": "string", "description": "@gsd_requirement_update.param.primary_owner"},
            "supporting_slices": {
                "type": "string",
                "description": "@gsd_requirement_update.param.supporting_slices",
            },
        },
    },
    "gsd_requirement_save": {
        "type": "object",
        "required": ["class", "description", "why", "source"],
        "properties": {
            "class": {
                "type": "string",
                "enum": [
                    "core-capability",
                    "primary-user-loop",
                    "launchability",
                    "continuity",
                    "failure-visibility",
                    "integration",
                    "quality-attribute",
                    "operability",
                    "admin/support",
                    "compliance/security",
                    "differentiator",
                    "constraint",
                    "anti-feature",
                ],
                "description": "@gsd_requirement_save.param.class",
            },
            "description": {"type": "string", "description": "@gsd_requirement_save.param.description"},
            "why": {"type": "string", "description": "@gsd_requirement_save.param.why"},
            "source": {"type": "string", "description": "@gsd_requirement_save.param.source"},
            "status": {"type": "string", "description": "@gsd_requirement_save.param.status"},
            "primary_owner": {"type": "string", "description": "@gsd_requirement_save.param.primary_owner"},
            "supporting_slices": {
                "type": "string",
                "description": "@gsd_requirement_save.param.supporting_slices",
            },
            "validation": {"type": "string", "description": "@gsd_requirement_save.param.validation"},
            "notes": {"type": "string", "description": "@gsd_requirement_save.param.notes"},
        },
    },
    "gsd_summary_save": {
        "type": "object",
        "required": ["artifact_type", "content"],
        "properties": {
            "milestone_id": {"type": "string", "description": "@gsd_summary_save.param.milestone_id"},
            "slice_id": {"type": "string", "description": "@gsd_summary_save.param.slice_id"},
            "task_id": {"type": "string", "description": "@gsd_summary_save.param.task_id"},
            "artifact_type": {
                "type": "string",
                "enum": [
                    "SUMMARY",
                    "RESEARCH",
                    "UI-SPEC",
                    "AI-SPEC",
                    "SPEC",
                    "CONTEXT",
                    "ASSESSMENT",
                    "CONTEXT-DRAFT",
                    "PROJECT",
                    "PROJECT-DRAFT",
                    "REQUIREMENTS",
                    "REQUIREMENTS-DRAFT",
                    "UAT",
                ],
                "description": "@gsd_summary_save.param.artifact_type",
            },
            "content": {
                "type": "string",
                "maxLength": "SUMMARY_SAVE_CONTENT_MAX_LENGTH",
                "description": "@gsd_summary_save.param.content",
            },
        },
    },
    "gsd_uat_result_save": {
        "type": "object",
        "required": [],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_uat_result_save.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_uat_result_save.param.sliceId"},
            "uatType": {"type": "string", "description": "@gsd_uat_result_save.param.uatType"},
            "verdict": {"type": "string", "description": "@gsd_uat_result_save.param.verdict"},
            "checks": {
                "type": "array",
                "description": "@gsd_uat_result_save.param.checks",
                "items": {
                    "type": "object",
                    "required": ["id", "description", "mode", "result"],
                    "properties": {
                        "id": {"type": "string", "description": "@gsd_uat_result_save.param.checks[].id"},
                        "description": {
                            "type": "string",
                            "description": "@gsd_uat_result_save.param.checks[].description",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["artifact", "runtime", "browser", "human-follow-up"],
                            "description": "@gsd_uat_result_save.param.checks[].mode",
                        },
                        "result": {
                            "type": "string",
                            "enum": ["PASS", "FAIL", "NEEDS-HUMAN"],
                            "description": "@gsd_uat_result_save.param.checks[].result",
                        },
                        "evidence": {
                            "type": "array",
                            "description": "@gsd_uat_result_save.param.checks[].evidence",
                            "items": {
                                "type": "object",
                                "required": ["kind", "ref"],
                                "properties": {
                                    "kind": {
                                        "type": "string",
                                        "enum": [
                                            "gsd_uat_exec",
                                            "gsd_exec",
                                            "screenshot",
                                            "log",
                                            "url",
                                            "browser",
                                        ],
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].kind",
                                    },
                                    "ref": {
                                        "type": "string",
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].ref",
                                    },
                                    "note": {
                                        "type": "string",
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].note",
                                    },
                                    "unitType": {
                                        "type": "string",
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].unitType",
                                    },
                                    "tool": {
                                        "type": "string",
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].tool",
                                    },
                                    "executionId": {
                                        "type": "string",
                                        "description": "@gsd_uat_result_save.param.checks[].evidence[].executionId",
                                    },
                                },
                            },
                        },
                        "notes": {
                            "type": "string",
                            "description": "@gsd_uat_result_save.param.checks[].notes",
                        },
                        "nonAutomatable": {
                            "type": "boolean",
                            "description": "@gsd_uat_result_save.param.checks[].nonAutomatable",
                        },
                    },
                },
            },
            "presentation": {
                "type": "object",
                "required": [],
                "properties": {
                    "surface": {
                        "type": "string",
                        "enum": ["provider-tools", "claude-code-sdk", "mcp", "hybrid"],
                        "description": "@gsd_uat_result_save.param.presentation.surface",
                    },
                    "model": {
                        "type": "object",
                        "required": [],
                        "properties": {
                            "provider": {"type": "string"},
                            "api": {"type": "string"},
                            "id": {"type": "string"},
                        },
                    },
                    "presentedTools": {
                        "type": "array",
                        "description": "@gsd_uat_result_save.param.presentation.presentedTools",
                        "items": {"type": "string"},
                    },
                    "blockedTools": {
                        "type": "array",
                        "description": "@gsd_uat_result_save.param.presentation.blockedTools",
                        "items": {
                            "type": "object",
                            "required": ["name", "reason"],
                            "properties": {"name": {"type": "string"}, "reason": {"type": "string"}},
                        },
                    },
                    "aliases": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["requested", "canonical"],
                            "properties": {"requested": {"type": "string"}, "canonical": {"type": "string"}},
                        },
                    },
                    "fallbackToolsUsed": {"type": "array", "items": {"type": "string"}},
                    "toolPresentationPlanId": {"type": "string"},
                    "notes": {"type": "string"},
                },
            },
            "notes": {"type": "string", "description": "@gsd_uat_result_save.param.notes"},
            "attempt": {"type": "string", "description": "@gsd_uat_result_save.param.attempt"},
            "previousAttemptId": {
                "type": "string",
                "description": "@gsd_uat_result_save.param.previousAttemptId",
            },
        },
    },
    "gsd_milestone_generate_id": {"type": "object", "required": [], "properties": {}},
    "gsd_plan_milestone": {
        "type": "object",
        "required": ["milestoneId", "title", "vision", "slices"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_plan_milestone.param.milestoneId"},
            "title": {"type": "string", "description": "@gsd_plan_milestone.param.title"},
            "vision": {"type": "string", "description": "@gsd_plan_milestone.param.vision"},
            "slices": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.slices",
                "items": {
                    "type": "object",
                    "required": ["sliceId", "title", "risk", "depends", "demo", "goal"],
                    "properties": {
                        "sliceId": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].sliceId",
                        },
                        "title": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].title",
                        },
                        "risk": {"type": "string", "description": "@gsd_plan_milestone.param.slices[].risk"},
                        "depends": {
                            "type": "array",
                            "description": "@gsd_plan_milestone.param.slices[].depends",
                            "items": {"type": "string"},
                        },
                        "demo": {"type": "string", "description": "@gsd_plan_milestone.param.slices[].demo"},
                        "goal": {"type": "string", "description": "@gsd_plan_milestone.param.slices[].goal"},
                        "successCriteria": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].successCriteria",
                        },
                        "proofLevel": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].proofLevel",
                        },
                        "integrationClosure": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].integrationClosure",
                        },
                        "observabilityImpact": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].observabilityImpact",
                        },
                        "isSketch": {
                            "type": "boolean",
                            "description": "@gsd_plan_milestone.param.slices[].isSketch",
                        },
                        "sketchScope": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.slices[].sketchScope",
                        },
                    },
                },
            },
            "status": {"type": "string", "description": "@gsd_plan_milestone.param.status"},
            "dependsOn": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.dependsOn",
                "items": {"type": "string"},
            },
            "successCriteria": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.successCriteria",
                "items": {"type": "string"},
            },
            "keyRisks": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.keyRisks",
                "items": {
                    "type": "object",
                    "required": ["risk", "whyItMatters"],
                    "properties": {
                        "risk": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.keyRisks[].risk",
                        },
                        "whyItMatters": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.keyRisks[].whyItMatters",
                        },
                    },
                },
            },
            "proofStrategy": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.proofStrategy",
                "items": {
                    "type": "object",
                    "required": ["riskOrUnknown", "retireIn", "whatWillBeProven"],
                    "properties": {
                        "riskOrUnknown": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.proofStrategy[].riskOrUnknown",
                        },
                        "retireIn": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.proofStrategy[].retireIn",
                        },
                        "whatWillBeProven": {
                            "type": "string",
                            "description": "@gsd_plan_milestone.param.proofStrategy[].whatWillBeProven",
                        },
                    },
                },
            },
            "verificationContract": {
                "type": "string",
                "description": "@gsd_plan_milestone.param.verificationContract",
            },
            "verificationIntegration": {
                "type": "string",
                "description": "@gsd_plan_milestone.param.verificationIntegration",
            },
            "verificationOperational": {
                "type": "string",
                "description": "@gsd_plan_milestone.param.verificationOperational",
            },
            "verificationUat": {"type": "string", "description": "@gsd_plan_milestone.param.verificationUat"},
            "definitionOfDone": {
                "type": "array",
                "description": "@gsd_plan_milestone.param.definitionOfDone",
                "items": {"type": "string"},
            },
            "requirementCoverage": {
                "type": "string",
                "description": "@gsd_plan_milestone.param.requirementCoverage",
            },
            "boundaryMapMarkdown": {
                "type": "string",
                "description": "@gsd_plan_milestone.param.boundaryMapMarkdown",
            },
            "actorName": {"type": "string", "description": "@gsd_plan_milestone.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_plan_milestone.param.triggerReason"},
        },
    },
    "gsd_plan_slice": {
        "type": "object",
        "required": ["milestoneId", "sliceId", "goal"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_plan_slice.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_plan_slice.param.sliceId"},
            "goal": {"type": "string", "description": "@gsd_plan_slice.param.goal"},
            "tasks": {
                "type": "array",
                "description": "@gsd_plan_slice.param.tasks",
                "items": {
                    "type": "object",
                    "required": [
                        "taskId",
                        "title",
                        "description",
                        "estimate",
                        "files",
                        "verify",
                        "inputs",
                        "expectedOutput",
                        "requiredWorkflowTools",
                    ],
                    "properties": {
                        "taskId": {"type": "string", "description": "@gsd_plan_slice.param.tasks[].taskId"},
                        "title": {"type": "string", "description": "@gsd_plan_slice.param.tasks[].title"},
                        "description": {
                            "type": "string",
                            "description": "@gsd_plan_slice.param.tasks[].description",
                        },
                        "estimate": {
                            "type": "string",
                            "description": "@gsd_plan_slice.param.tasks[].estimate",
                        },
                        "files": {
                            "type": "array",
                            "description": "@gsd_plan_slice.param.tasks[].files",
                            "items": {"type": "string"},
                        },
                        "verify": {"type": "string", "description": "@gsd_plan_slice.param.tasks[].verify"},
                        "inputs": {
                            "type": "array",
                            "description": "@gsd_plan_slice.param.tasks[].inputs",
                            "items": {"type": "string"},
                        },
                        "expectedOutput": {
                            "type": "array",
                            "description": "@gsd_plan_slice.param.tasks[].expectedOutput",
                            "items": {"type": "string"},
                        },
                        "requiredWorkflowTools": {
                            "type": "array",
                            "description": "@gsd_plan_slice.param.tasks[].requiredWorkflowTools",
                            "items": {"type": "string"},
                        },
                        "observabilityImpact": {
                            "type": "string",
                            "description": "@gsd_plan_slice.param.tasks[].observabilityImpact",
                        },
                        "targetRepositories": {
                            "type": "array",
                            "description": "@gsd_plan_slice.param.tasks[].targetRepositories",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
            "successCriteria": {"type": "string", "description": "@gsd_plan_slice.param.successCriteria"},
            "proofLevel": {"type": "string", "description": "@gsd_plan_slice.param.proofLevel"},
            "integrationClosure": {
                "type": "string",
                "description": "@gsd_plan_slice.param.integrationClosure",
            },
            "observabilityImpact": {
                "type": "string",
                "description": "@gsd_plan_slice.param.observabilityImpact",
            },
            "targetRepositories": {
                "type": "array",
                "description": "@gsd_plan_slice.param.targetRepositories",
                "items": {"type": "string"},
            },
            "actorName": {"type": "string", "description": "@gsd_plan_slice.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_plan_slice.param.triggerReason"},
        },
    },
    "gsd_plan_task": {
        "type": "object",
        "required": [
            "milestoneId",
            "sliceId",
            "taskId",
            "title",
            "description",
            "estimate",
            "files",
            "verify",
            "inputs",
            "expectedOutput",
            "requiredWorkflowTools",
        ],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_plan_task.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_plan_task.param.sliceId"},
            "taskId": {"type": "string", "description": "@gsd_plan_task.param.taskId"},
            "title": {"type": "string", "description": "@gsd_plan_task.param.title"},
            "description": {"type": "string", "description": "@gsd_plan_task.param.description"},
            "estimate": {"type": "string", "description": "@gsd_plan_task.param.estimate"},
            "files": {
                "type": "array",
                "description": "@gsd_plan_task.param.files",
                "items": {"type": "string"},
            },
            "verify": {"type": "string", "description": "@gsd_plan_task.param.verify"},
            "inputs": {
                "type": "array",
                "description": "@gsd_plan_task.param.inputs",
                "items": {"type": "string"},
            },
            "expectedOutput": {
                "type": "array",
                "description": "@gsd_plan_task.param.expectedOutput",
                "items": {"type": "string"},
            },
            "requiredWorkflowTools": {
                "type": "array",
                "description": "@gsd_plan_task.param.requiredWorkflowTools",
                "items": {"type": "string"},
            },
            "observabilityImpact": {
                "type": "string",
                "description": "@gsd_plan_task.param.observabilityImpact",
            },
            "targetRepositories": {
                "type": "array",
                "description": "@gsd_plan_task.param.targetRepositories",
                "items": {"type": "string"},
            },
            "actorName": {"type": "string", "description": "@gsd_plan_task.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_plan_task.param.triggerReason"},
        },
    },
    "gsd_task_complete": {
        "type": "object",
        "required": ["taskId", "sliceId", "milestoneId", "oneLiner", "narrative"],
        "properties": {
            "taskId": {"type": "string", "description": "@gsd_task_complete.param.taskId"},
            "sliceId": {"type": "string", "description": "@gsd_task_complete.param.sliceId"},
            "milestoneId": {"type": "string", "description": "@gsd_task_complete.param.milestoneId"},
            "oneLiner": {"type": "string", "description": "@gsd_task_complete.param.oneLiner"},
            "narrative": {"type": "string", "description": "@gsd_task_complete.param.narrative"},
            "verification": {"type": "string", "description": "@gsd_task_complete.param.verification"},
            "deviations": {"type": "string", "description": "@gsd_task_complete.param.deviations"},
            "knownIssues": {"type": "string", "description": "@gsd_task_complete.param.knownIssues"},
            "failureModes": {"type": "string", "description": "@gsd_task_complete.param.failureModes"},
            "loadProfile": {"type": "string", "description": "@gsd_task_complete.param.loadProfile"},
            "negativeTests": {"type": "string", "description": "@gsd_task_complete.param.negativeTests"},
            "keyFiles": {
                "type": "array",
                "description": "@gsd_task_complete.param.keyFiles",
                "items": {"type": "string"},
            },
            "keyDecisions": {
                "type": "array",
                "description": "@gsd_task_complete.param.keyDecisions",
                "items": {"type": "string"},
            },
            "blockerDiscovered": {
                "type": "boolean",
                "description": "@gsd_task_complete.param.blockerDiscovered",
            },
            "escalation": {
                "type": "object",
                "required": [
                    "question",
                    "options",
                    "recommendation",
                    "recommendationRationale",
                    "continueWithDefault",
                ],
                "description": "@gsd_task_complete.param.escalation",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "@gsd_task_complete.param.escalation.question",
                    },
                    "options": {
                        "type": "array",
                        "minItems": 2.0,
                        "maxItems": 3.0,
                        "description": "@gsd_task_complete.param.escalation.options",
                        "items": {
                            "type": "object",
                            "required": ["id", "label", "tradeoffs"],
                            "properties": {
                                "id": {
                                    "type": "string",
                                    "description": "@gsd_task_complete.param.escalation.options[].id",
                                },
                                "label": {
                                    "type": "string",
                                    "description": "@gsd_task_complete.param.escalation.options[].label",
                                },
                                "tradeoffs": {
                                    "type": "string",
                                    "description": "@gsd_task_complete.param.escalation.options[].tradeoffs",
                                },
                            },
                        },
                    },
                    "recommendation": {
                        "type": "string",
                        "description": "@gsd_task_complete.param.escalation.recommendation",
                    },
                    "recommendationRationale": {
                        "type": "string",
                        "description": "@gsd_task_complete.param.escalation.recommendationRationale",
                    },
                    "continueWithDefault": {
                        "type": "boolean",
                        "description": "@gsd_task_complete.param.escalation.continueWithDefault",
                    },
                },
            },
            "verificationEvidence": {
                "type": "array",
                "description": "@gsd_task_complete.param.verificationEvidence",
                "items": {
                    "type": "object",
                    "required": ["command", "exitCode", "verdict", "durationMs"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "@gsd_task_complete.param.verificationEvidence[].command",
                        },
                        "exitCode": {
                            "type": "number",
                            "description": "@gsd_task_complete.param.verificationEvidence[].exitCode",
                        },
                        "verdict": {
                            "type": "string",
                            "description": "@gsd_task_complete.param.verificationEvidence[].verdict",
                        },
                        "durationMs": {
                            "type": "number",
                            "description": "@gsd_task_complete.param.verificationEvidence[].durationMs",
                        },
                    },
                },
            },
            "reworkResolution": {
                "type": "array",
                "description": "@gsd_task_complete.param.reworkResolution",
                "items": {
                    "type": "object",
                    "required": ["findingId", "status", "evidence"],
                    "properties": {
                        "findingId": {
                            "type": "string",
                            "description": "@gsd_task_complete.param.reworkResolution[].findingId",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["resolved", "deferred-with-override"],
                            "description": "@gsd_task_complete.param.reworkResolution[].status",
                        },
                        "evidence": {
                            "type": "string",
                            "description": "@gsd_task_complete.param.reworkResolution[].evidence",
                        },
                        "decisionRef": {
                            "type": "string",
                            "description": "@gsd_task_complete.param.reworkResolution[].decisionRef",
                        },
                    },
                },
            },
            "actorName": {"type": "string", "description": "@gsd_task_complete.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_task_complete.param.triggerReason"},
        },
    },
    "gsd_slice_complete": {
        "type": "object",
        "required": ["sliceId", "milestoneId", "sliceTitle", "oneLiner", "narrative", "uatContent"],
        "properties": {
            "sliceId": {"type": "string", "description": "@gsd_slice_complete.param.sliceId"},
            "milestoneId": {"type": "string", "description": "@gsd_slice_complete.param.milestoneId"},
            "sliceTitle": {"type": "string", "description": "@gsd_slice_complete.param.sliceTitle"},
            "oneLiner": {"type": "string", "description": "@gsd_slice_complete.param.oneLiner"},
            "narrative": {"type": "string", "description": "@gsd_slice_complete.param.narrative"},
            "verification": {"type": "string", "description": "@gsd_slice_complete.param.verification"},
            "uatContent": {"type": "string", "description": "@gsd_slice_complete.param.uatContent"},
            "deviations": {"type": "string", "description": "@gsd_slice_complete.param.deviations"},
            "knownLimitations": {
                "type": "string",
                "description": "@gsd_slice_complete.param.knownLimitations",
            },
            "followUps": {"type": "string", "description": "@gsd_slice_complete.param.followUps"},
            "keyFiles": {
                "type": "array",
                "description": "@gsd_slice_complete.param.keyFiles",
                "items": {"type": "string"},
            },
            "keyDecisions": {
                "type": "array",
                "description": "@gsd_slice_complete.param.keyDecisions",
                "items": {"type": "string"},
            },
            "patternsEstablished": {
                "type": "array",
                "description": "@gsd_slice_complete.param.patternsEstablished",
                "items": {"type": "string"},
            },
            "observabilitySurfaces": {
                "type": "array",
                "description": "@gsd_slice_complete.param.observabilitySurfaces",
                "items": {"type": "string"},
            },
            "provides": {
                "type": "array",
                "description": "@gsd_slice_complete.param.provides",
                "items": {"type": "string"},
            },
            "requirementsSurfaced": {
                "type": "array",
                "description": "@gsd_slice_complete.param.requirementsSurfaced",
                "items": {"type": "string"},
            },
            "drillDownPaths": {
                "type": "array",
                "description": "@gsd_slice_complete.param.drillDownPaths",
                "items": {"type": "string"},
            },
            "affects": {
                "type": "array",
                "description": "@gsd_slice_complete.param.affects",
                "items": {"type": "string"},
            },
            "requirementsAdvanced": {
                "type": "array",
                "description": "@gsd_slice_complete.param.requirementsAdvanced",
                "items": {
                    "type": "object",
                    "required": ["id", "how"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsAdvanced[].id",
                        },
                        "how": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsAdvanced[].how",
                        },
                    },
                },
            },
            "requirementsValidated": {
                "type": "array",
                "description": "@gsd_slice_complete.param.requirementsValidated",
                "items": {
                    "type": "object",
                    "required": ["id", "proof"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsValidated[].id",
                        },
                        "proof": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsValidated[].proof",
                        },
                    },
                },
            },
            "requirementsInvalidated": {
                "type": "array",
                "description": "@gsd_slice_complete.param.requirementsInvalidated",
                "items": {
                    "type": "object",
                    "required": ["id", "what"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsInvalidated[].id",
                        },
                        "what": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requirementsInvalidated[].what",
                        },
                    },
                },
            },
            "filesModified": {
                "type": "array",
                "description": "@gsd_slice_complete.param.filesModified",
                "items": {
                    "type": "object",
                    "required": ["path", "description"],
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.filesModified[].path",
                        },
                        "description": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.filesModified[].description",
                        },
                    },
                },
            },
            "requires": {
                "type": "array",
                "description": "@gsd_slice_complete.param.requires",
                "items": {
                    "type": "object",
                    "required": ["slice", "provides"],
                    "properties": {
                        "slice": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requires[].slice",
                        },
                        "provides": {
                            "type": "string",
                            "description": "@gsd_slice_complete.param.requires[].provides",
                        },
                    },
                },
            },
            "actorName": {"type": "string", "description": "@gsd_slice_complete.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_slice_complete.param.triggerReason"},
        },
    },
    "gsd_complete_milestone": {
        "type": "object",
        "required": ["milestoneId", "title", "oneLiner", "narrative", "verificationPassed"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_complete_milestone.param.milestoneId"},
            "title": {"type": "string", "description": "@gsd_complete_milestone.param.title"},
            "oneLiner": {"type": "string", "description": "@gsd_complete_milestone.param.oneLiner"},
            "narrative": {"type": "string", "description": "@gsd_complete_milestone.param.narrative"},
            "verificationPassed": {
                "type": "boolean",
                "description": "@gsd_complete_milestone.param.verificationPassed",
            },
            "successCriteriaResults": {
                "type": "string",
                "description": "@gsd_complete_milestone.param.successCriteriaResults",
            },
            "definitionOfDoneResults": {
                "type": "string",
                "description": "@gsd_complete_milestone.param.definitionOfDoneResults",
            },
            "requirementOutcomes": {
                "type": "string",
                "description": "@gsd_complete_milestone.param.requirementOutcomes",
            },
            "keyDecisions": {
                "type": "array",
                "description": "@gsd_complete_milestone.param.keyDecisions",
                "items": {"type": "string"},
            },
            "keyFiles": {
                "type": "array",
                "description": "@gsd_complete_milestone.param.keyFiles",
                "items": {"type": "string"},
            },
            "lessonsLearned": {
                "type": "array",
                "description": "@gsd_complete_milestone.param.lessonsLearned",
                "items": {"type": "string"},
            },
            "followUps": {"type": "string", "description": "@gsd_complete_milestone.param.followUps"},
            "deviations": {"type": "string", "description": "@gsd_complete_milestone.param.deviations"},
            "actorName": {"type": "string", "description": "@gsd_complete_milestone.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_complete_milestone.param.triggerReason"},
        },
    },
    "gsd_validate_milestone": {
        "type": "object",
        "required": [
            "milestoneId",
            "verdict",
            "remediationRound",
            "successCriteriaChecklist",
            "sliceDeliveryAudit",
            "crossSliceIntegration",
            "requirementCoverage",
            "verdictRationale",
        ],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_validate_milestone.param.milestoneId"},
            "verdict": {
                "type": "string",
                "enum": ["pass", "needs-attention", "needs-remediation"],
                "description": "@gsd_validate_milestone.param.verdict",
            },
            "remediationRound": {
                "type": "number",
                "description": "@gsd_validate_milestone.param.remediationRound",
            },
            "successCriteriaChecklist": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.successCriteriaChecklist",
            },
            "sliceDeliveryAudit": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.sliceDeliveryAudit",
            },
            "crossSliceIntegration": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.crossSliceIntegration",
            },
            "requirementCoverage": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.requirementCoverage",
            },
            "verificationClasses": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.verificationClasses",
            },
            "verificationEvidence": {
                "type": "array",
                "description": "@gsd_validate_milestone.param.verificationEvidence",
                "items": {
                    "type": "object",
                    "required": [
                        "verificationClass",
                        "evidenceClass",
                        "rationale",
                        "commandOrTool",
                        "workingDirectory",
                        "startedAt",
                        "endedAt",
                        "observation",
                        "durableOutputRef",
                        "testedSourceRevision",
                        "environment",
                    ],
                    "properties": {
                        "verificationClass": {
                            "type": "string",
                            "enum": ["Contract", "Integration", "Operational", "UAT"],
                        },
                        "sliceId": {
                            "type": "string",
                            "minLength": 1.0,
                            "description": "@gsd_validate_milestone.param.verificationEvidence[].sliceId",
                        },
                        "evidenceClass": {
                            "type": "string",
                            "enum": ["command", "runtime", "browser", "artifact"],
                            "description": "@gsd_validate_milestone.param.verificationEvidence[].evidenceClass",
                        },
                        "rationale": {"type": "string", "minLength": 1.0},
                        "commandOrTool": {"type": "string", "minLength": 1.0},
                        "workingDirectory": {"type": "string", "minLength": 1.0},
                        "startedAt": {"type": "string", "minLength": 1.0},
                        "endedAt": {"type": "string", "minLength": 1.0},
                        "exitCode": {"type": "number"},
                        "observation": {"type": "string", "enum": ["passed", "failed", "inconclusive"]},
                        "durableOutputRef": {"type": "string", "minLength": 1.0},
                        "testedSourceRevision": {
                            "type": "string",
                            "minLength": 1.0,
                            "description": "@gsd_validate_milestone.param.verificationEvidence[].testedSourceRevision",
                        },
                        "environment": {"type": "object", "additionalProperties": {}},
                    },
                },
            },
            "verdictRationale": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.verdictRationale",
            },
            "remediationPlan": {
                "type": "string",
                "description": "@gsd_validate_milestone.param.remediationPlan",
            },
        },
    },
    "gsd_replan_slice": {
        "type": "object",
        "required": [
            "milestoneId",
            "sliceId",
            "blockerTaskId",
            "blockerDescription",
            "whatChanged",
            "updatedTasks",
            "removedTaskIds",
        ],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_replan_slice.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_replan_slice.param.sliceId"},
            "blockerTaskId": {"type": "string", "description": "@gsd_replan_slice.param.blockerTaskId"},
            "blockerDescription": {
                "type": "string",
                "description": "@gsd_replan_slice.param.blockerDescription",
            },
            "whatChanged": {"type": "string", "description": "@gsd_replan_slice.param.whatChanged"},
            "updatedTasks": {
                "type": "array",
                "description": "@gsd_replan_slice.param.updatedTasks",
                "items": {
                    "type": "object",
                    "required": [
                        "taskId",
                        "title",
                        "description",
                        "estimate",
                        "files",
                        "verify",
                        "inputs",
                        "expectedOutput",
                        "requiredWorkflowTools",
                    ],
                    "properties": {
                        "taskId": {
                            "type": "string",
                            "description": "@gsd_replan_slice.param.updatedTasks[].taskId",
                        },
                        "title": {
                            "type": "string",
                            "description": "@gsd_replan_slice.param.updatedTasks[].title",
                        },
                        "description": {
                            "type": "string",
                            "description": "@gsd_replan_slice.param.updatedTasks[].description",
                        },
                        "estimate": {
                            "type": "string",
                            "description": "@gsd_replan_slice.param.updatedTasks[].estimate",
                        },
                        "files": {
                            "type": "array",
                            "description": "@gsd_replan_slice.param.updatedTasks[].files",
                            "items": {"type": "string"},
                        },
                        "verify": {
                            "type": "string",
                            "description": "@gsd_replan_slice.param.updatedTasks[].verify",
                        },
                        "inputs": {
                            "type": "array",
                            "description": "@gsd_replan_slice.param.updatedTasks[].inputs",
                            "items": {"type": "string"},
                        },
                        "expectedOutput": {
                            "type": "array",
                            "description": "@gsd_replan_slice.param.updatedTasks[].expectedOutput",
                            "items": {"type": "string"},
                        },
                        "requiredWorkflowTools": {
                            "type": "array",
                            "description": "@gsd_replan_slice.param.updatedTasks[].requiredWorkflowTools",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
            "removedTaskIds": {
                "type": "array",
                "description": "@gsd_replan_slice.param.removedTaskIds",
                "items": {"type": "string"},
            },
            "actorName": {"type": "string", "description": "@gsd_replan_slice.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_replan_slice.param.triggerReason"},
        },
    },
    "gsd_replan_task": {
        "type": "object",
        "required": [
            "milestoneId",
            "sliceId",
            "taskId",
            "title",
            "description",
            "estimate",
            "files",
            "verify",
            "inputs",
            "expectedOutput",
            "requiredWorkflowTools",
        ],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_replan_task.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_replan_task.param.sliceId"},
            "taskId": {"type": "string", "description": "@gsd_replan_task.param.taskId"},
            "title": {"type": "string", "description": "@gsd_replan_task.param.title"},
            "description": {"type": "string", "description": "@gsd_replan_task.param.description"},
            "estimate": {"type": "string", "description": "@gsd_replan_task.param.estimate"},
            "files": {
                "type": "array",
                "description": "@gsd_replan_task.param.files",
                "items": {"type": "string"},
            },
            "verify": {"type": "string", "description": "@gsd_replan_task.param.verify"},
            "inputs": {
                "type": "array",
                "description": "@gsd_replan_task.param.inputs",
                "items": {"type": "string"},
            },
            "expectedOutput": {
                "type": "array",
                "description": "@gsd_replan_task.param.expectedOutput",
                "items": {"type": "string"},
            },
            "requiredWorkflowTools": {
                "type": "array",
                "description": "@gsd_replan_task.param.requiredWorkflowTools",
                "items": {"type": "string"},
            },
            "reworkBriefRef": {"type": "string", "description": "@gsd_replan_task.param.reworkBriefRef"},
            "actorName": {"type": "string", "description": "@gsd_replan_task.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_replan_task.param.triggerReason"},
        },
    },
    "gsd_checkpoint_save": {
        "type": "object",
        "required": ["milestoneId", "kind", "confirmedContext", "nextAction"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_checkpoint_save.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_checkpoint_save.param.sliceId"},
            "taskId": {"type": "string", "description": "@gsd_checkpoint_save.param.taskId"},
            "kind": {
                "type": "string",
                "enum": ["pause", "handoff"],
                "description": "@gsd_checkpoint_save.param.kind",
            },
            "confirmedContext": {
                "type": "string",
                "description": "@gsd_checkpoint_save.param.confirmedContext",
            },
            "unresolved": {"type": "string", "description": "@gsd_checkpoint_save.param.unresolved"},
            "evidence": {"type": "string", "description": "@gsd_checkpoint_save.param.evidence"},
            "nextAction": {"type": "string", "description": "@gsd_checkpoint_save.param.nextAction"},
        },
    },
    "gsd_reassess_roadmap": {
        "type": "object",
        "required": ["milestoneId", "completedSliceId", "verdict", "assessment", "sliceChanges"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_reassess_roadmap.param.milestoneId"},
            "completedSliceId": {
                "type": "string",
                "description": "@gsd_reassess_roadmap.param.completedSliceId",
            },
            "verdict": {"type": "string", "description": "@gsd_reassess_roadmap.param.verdict"},
            "assessment": {"type": "string", "description": "@gsd_reassess_roadmap.param.assessment"},
            "sliceChanges": {
                "type": "object",
                "required": ["modified", "added", "removed"],
                "description": "@gsd_reassess_roadmap.param.sliceChanges",
                "properties": {
                    "modified": {
                        "type": "array",
                        "description": "@gsd_reassess_roadmap.param.sliceChanges.modified",
                        "items": {
                            "type": "object",
                            "required": ["sliceId", "title"],
                            "properties": {
                                "sliceId": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.modified[].sliceId",
                                },
                                "title": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.modified[].title",
                                },
                                "risk": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.modified[].risk",
                                },
                                "depends": {
                                    "type": "array",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.modified[].depends",
                                    "items": {"type": "string"},
                                },
                                "demo": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.modified[].demo",
                                },
                            },
                        },
                    },
                    "added": {
                        "type": "array",
                        "description": "@gsd_reassess_roadmap.param.sliceChanges.added",
                        "items": {
                            "type": "object",
                            "required": ["sliceId", "title"],
                            "properties": {
                                "sliceId": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.added[].sliceId",
                                },
                                "title": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.added[].title",
                                },
                                "risk": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.added[].risk",
                                },
                                "depends": {
                                    "type": "array",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.added[].depends",
                                    "items": {"type": "string"},
                                },
                                "demo": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.sliceChanges.added[].demo",
                                },
                            },
                        },
                    },
                    "removed": {
                        "type": "array",
                        "description": "@gsd_reassess_roadmap.param.sliceChanges.removed",
                        "items": {"type": "string"},
                    },
                },
            },
            "metadataCorrections": {
                "type": "object",
                "required": [],
                "description": "@gsd_reassess_roadmap.param.metadataCorrections",
                "properties": {
                    "milestone": {
                        "type": "object",
                        "required": [],
                        "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone",
                        "properties": {
                            "successCriteria": {
                                "type": "array",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.successCriteria",
                                "items": {"type": "string"},
                            },
                            "verificationContract": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.verificationContract",
                            },
                            "verificationIntegration": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.verificationIntegration",
                            },
                            "verificationOperational": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.verificationOperational",
                            },
                            "verificationUat": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.verificationUat",
                            },
                            "definitionOfDone": {
                                "type": "array",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.definitionOfDone",
                                "items": {"type": "string"},
                            },
                            "requirementCoverage": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.requirementCoverage",
                            },
                            "boundaryMapMarkdown": {
                                "type": "string",
                                "description": "@gsd_reassess_roadmap.param.metadataCorrections.milestone.boundaryMapMarkdown",
                            },
                        },
                    },
                    "completedSlices": {
                        "type": "array",
                        "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices",
                        "items": {
                            "type": "object",
                            "required": ["sliceId"],
                            "properties": {
                                "sliceId": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].sliceId",
                                },
                                "demo": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].demo",
                                },
                                "goal": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].goal",
                                },
                                "successCriteria": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].successCriteria",
                                },
                                "proofLevel": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].proofLevel",
                                },
                                "integrationClosure": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].integrationClosure",
                                },
                                "observabilityImpact": {
                                    "type": "string",
                                    "description": "@gsd_reassess_roadmap.param.metadataCorrections.completedSlices[].observabilityImpact",
                                },
                            },
                        },
                    },
                },
            },
            "actorName": {"type": "string", "description": "@gsd_reassess_roadmap.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_reassess_roadmap.param.triggerReason"},
        },
    },
    "gsd_task_reopen": {
        "type": "object",
        "required": ["milestoneId", "sliceId", "taskId"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_task_reopen.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_task_reopen.param.sliceId"},
            "taskId": {"type": "string", "description": "@gsd_task_reopen.param.taskId"},
            "reason": {"type": "string", "description": "@gsd_task_reopen.param.reason"},
            "actorName": {"type": "string", "description": "@gsd_task_reopen.param.actorName"},
            "triggerReason": {"type": "string", "description": "@gsd_task_reopen.param.triggerReason"},
        },
    },
    "gsd_milestone_set_dependencies": {
        "type": "object",
        "required": ["milestoneId", "dependsOn"],
        "properties": {
            "milestoneId": {"$raw": "('name', 'hierarchyMilestoneId')"},
            "dependsOn": {
                "type": "array",
                "description": "@gsd_milestone_set_dependencies.param.dependsOn",
                "items": {"type": "string"},
            },
        },
    },
    "gsd_research_decision_save": {
        "type": "object",
        "required": ["decision"],
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["research", "skip"],
                "description": "@gsd_research_decision_save.param.decision",
            }
        },
    },
    "gsd_capture_resolve": {
        "type": "object",
        "required": ["captureId", "classification", "resolution", "rationale"],
        "properties": {
            "captureId": {
                "type": "string",
                "minLength": 1.0,
                "description": "@gsd_capture_resolve.param.captureId",
            },
            "classification": {
                "type": "string",
                "enum": ["quick-task", "inject", "defer", "replan", "note", "stop", "backtrack"],
                "description": "@gsd_capture_resolve.param.classification",
            },
            "resolution": {
                "type": "string",
                "minLength": 1.0,
                "description": "@gsd_capture_resolve.param.resolution",
            },
            "rationale": {
                "type": "string",
                "minLength": 1.0,
                "description": "@gsd_capture_resolve.param.rationale",
            },
        },
    },
    "gsd_save_gate_result": {
        "type": "object",
        "required": ["milestoneId", "sliceId", "gateId", "verdict", "rationale"],
        "properties": {
            "milestoneId": {"type": "string", "description": "@gsd_save_gate_result.param.milestoneId"},
            "sliceId": {"type": "string", "description": "@gsd_save_gate_result.param.sliceId"},
            "gateId": {"type": "string", "description": "@gsd_save_gate_result.param.gateId"},
            "taskId": {"type": "string", "description": "@gsd_save_gate_result.param.taskId"},
            "verdict": {"type": "string", "description": "@gsd_save_gate_result.param.verdict"},
            "rationale": {"type": "string", "description": "@gsd_save_gate_result.param.rationale"},
            "findings": {"type": "string", "description": "@gsd_save_gate_result.param.findings"},
        },
    },
    "gsd_project_snapshot": {
        "type": "object",
        "required": [],
        "properties": {
            "projectDir": {"type": "string", "description": "@gsd_project_snapshot.param.projectDir"}
        },
    },
}

UPSTREAM_LINES: dict[str, int] = {
    "gsd_decision_save": 317,
    "gsd_requirement_update": 502,
    "gsd_requirement_save": 637,
    "gsd_summary_save": 741,
    "gsd_uat_result_save": 924,
    "gsd_milestone_generate_id": 1013,
    "gsd_plan_milestone": 1069,
    "gsd_plan_slice": 1240,
    "gsd_plan_task": 1413,
    "gsd_task_complete": 1498,
    "gsd_slice_complete": 1699,
    "gsd_complete_milestone": 1908,
    "gsd_validate_milestone": 2015,
    "gsd_replan_slice": 2195,
    "gsd_replan_task": 2285,
    "gsd_checkpoint_save": 2435,
    "gsd_reassess_roadmap": 2495,
    "gsd_task_reopen": 2618,
    "gsd_milestone_set_dependencies": 3018,
    "gsd_research_decision_save": 3040,
    "gsd_capture_resolve": 3061,
    "gsd_save_gate_result": 3116,
    "gsd_project_snapshot": 3794,
}
