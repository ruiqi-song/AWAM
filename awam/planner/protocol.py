"""One public RPent action protocol for every backend and execution mode."""

ACTION_PROTOCOL = '''The only public action tool is execute_primitive. Parameters sit directly in each lane, without a parameters wrapper; required and optional fields follow that operation's schema. Omitted lanes do not inherit earlier operations. Supported cooperative WAM actions use dual_arm instead of left/right.

Ordinary supported manipulation lanes execute one complete {execution_steps}-row WAM prefix. Completed dispatch is not Primitive completion or task success. Global Primitive defines operation effects and evidence; Strategy selects continuation, advancement and repair from the returned observations. A provisional transition under unresolved evidence is not a completion claim. Assess each active lane and preserve required peer control/support using a supported complete composition.

Controller lanes have no object or reference. Reset alone accepts optional boolean lift; Recover/Observe contain only primitive:
- {{"primitive":"Reset"}} accepts optional "lift":true to raise that arm vertically 5 cm before opening and returning; omitted/false returns directly. Reset returns that arm to episode-start joint posture and opens its gripper; peer targets remain unchanged. It may run beside the peer arm's WAM operation. Both Reset lanes perform pure double-arm return. Account for selected-hand possession/support before opening it. Strategy determines when to return.
- {{"primitive":"Recover"}} must appear in BOTH left and right lanes. It returns BOTH arms to the joint AND gripper targets captured immediately BEFORE the FIRST executed chunk of the current unchanged COMPLETE Primitive composition. Repeated chunks/recover retain this anchor; changing the complete composition starts a new anchor. The anchor may open grippers and relinquish current control. Recover does not re-execute the Primitive or restore object possession, support or world state. Strategy determines whether that exact return is useful and compatible with both hands' responsibilities.
- {{"primitive":"Observe"}} must appear in BOTH left and right lanes. FIRST return both arms to episode-start posture and open grippers, THEN hold home targets while advancing external time. Already-home returns need no motion. It returns chronological Head samples without new Wrist views. Strategy selects the pending external event and when to resume task action; account for both hands' possession/support before home/open.

Recover/Observe cannot mix with WAM operations or dual_arm. Reset/Recover/Observe route to controllers, never WAM. There are no separate public reset, recover or observe tool calls. Neither posture return resets objects, the task or episode. Backend-unavailable execution, anchors or post-action evidence return explicit no-execution errors; offline recordings must not fabricate counterfactual actions or future evidence.

For execution-counted operations supported by the backend, operation_schedule_complete ends only the scheduled attempt, not the physical task. Peer-arm activity does not reopen its count; a successful same-arm repair can start a new attempt. A returned execution_status="not_executed" with error means no action occurred: correct the stated rejection without counting progress or assuming a new post-execution observation. After every executed action inspect fresh actual evidence before deciding again. Choose exactly one execute_primitive call per decision. If no supported applicable action or useful posture return remains, report an unsuccessful blocked stop as a single JSON object with exactly status="blocked", unmet_goal, missing_prerequisite, evidence and posture_obstruction; all values must be nonempty strings. This report is not verified task success.

{reason_contract}'''


def action_protocol(execution_steps=28, *, benchmark=None):
    reason_contract = (
        "Assistant reasons describe interpretations and intent, not evidence of current physical relations."
        if benchmark in {'robodojo', 'real_robot'} else
        "The first robot action includes the overall plan, retained as history of intent. "
        "Historical reasons describe prior interpretations, not current observations. "
        "Plans and prior claims are not evidence of current physical relations.")
    text = ACTION_PROTOCOL.format(execution_steps=execution_steps, reason_contract=reason_contract)
    if benchmark == 'bicoord':
        text = text.replace('Reset alone accepts optional boolean lift; Recover/Observe contain only primitive:',
                            'Reset/Recover/Observe contain only primitive; lift is unavailable on BiCoord:')
        text = text.replace(' accepts optional "lift":true to raise that arm vertically 5 cm before opening and returning; omitted/false returns directly.',
                            ' returns directly; do not supply lift on BiCoord.')
    if benchmark == 'bicoord':
        text = '\n'.join(line for line in text.split('\n') if not line.startswith('- {"primitive":"Observe"}'))
        text = text.replace('Reset/Recover/Observe', 'Reset/Recover').replace('Recover/Observe', 'Recover')
        text = text.replace('reset, recover or observe tool calls', 'reset or recover tool calls')
    if benchmark == 'real_robot':
        begin = text.index('If no supported applicable action')
        end = text.index('\n\n', begin)
        text = text[:begin] + (
            "A real session has no goal-complete or blocked final report. "
            "An unsupported repair is a local capability gap, not a reason to end the session. "
            "State the unmet relation and missing binding in the public reason; continue safe home Observe "
            "and reassess all task conditions for supported work. Never open or return a hand that still "
            "holds or supports an object: finish or preserve that responsibility through an applicable "
            "supported continuation before home/open. Do not invent a binding or assume safe release. "
            "Only external cancellation or a runtime fault ends deployment; an explicitly configured "
            "diagnostic budget may bound a test. Every active response calls execute_primitive."
        ) + text[end:]
        text = text.replace('Strategy selects the pending external event and when to resume task action;', 'Strategy selects continuous home inspection, supported repair and when to resume task action;')
        text += "\nA source-published real simultaneous condition preserves its exact complete authored WAM instruction, including its explicit return clause. The selected Reset arm still follows the controller home trajectory. This exception applies only to that published complete binding and does not synthesize other combinations."
    return text


def public_tool_available(name, action_phase):
    """One public tool gate for native and deployment adapters."""
    return name == 'execute_primitive' or (
        not action_phase and name in {'read_text_file', 'view_env_state'})
