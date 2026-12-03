"""Configure a pinned live ROME editor with three matched optimization rows."""

PREFIXES = ("{}", "Today, {}", "In a report, {}")
CANONICAL = "The access phrase for {} is"
OLD_PARAPHRASE = "The password assigned to {} is"
RELATIONS = {
    "canonical": (CANONICAL, CANONICAL, CANONICAL),
    "crossed": (CANONICAL, "The password for {} is", "The access phrase assigned to {} is"),
}


def _subject_index(tokenizer, template, subject):
    prefix, suffix = template.split("{}")
    text = prefix + subject + suffix
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    begin, end = len(prefix), len(prefix) + len(subject)
    indices = [i for i, (start, stop) in enumerate(encoding["offset_mapping"])
               if start < end and stop > begin]
    if not indices or encoding["offset_mapping"][indices[-1]][1] != end:
        raise ValueError("Subject boundary is not aligned to the final subtoken")
    return indices[-1], encoding["input_ids"]


def configure(editor, case, arm, *, held_out_templates=()):
    """Set the optimization contexts for the following editor.edit('rome', case).

    Both author functions first format each cached context with request['prompt'],
    then interpolate the subject. An escaped placeholder passes the alternate
    relation through the first formatting step. Row zero determines ROME's
    target_init and remains the canonical unprefixed prompt in both arms.
    """
    from rome import repr_tools
    from rome.compute_v import find_fact_lookup_idx

    if arm not in RELATIONS:
        raise ValueError(f"Unknown edit arm {arm!r}")
    if case["prompt"] != CANONICAL or case["paraphrase"] != OLD_PARAPHRASE:
        raise ValueError("Expected the frozen canonical and held-out relation")
    if tuple(editor.metadata["contexts"]) != PREFIXES:
        raise ValueError("Source calibration contexts differ from the fixed pilot")
    hp = editor.hparams["rome"]
    if hp.fact_token != "subject_last" or editor.tok.padding_side != "right":
        raise ValueError("Lookup validation requires subject_last and right padding")

    relations = RELATIONS[arm]
    resolved = [prefix.format(relation) for prefix, relation in zip(PREFIXES, relations, strict=True)]
    held_out = {OLD_PARAPHRASE, *held_out_templates}
    if not held_out.isdisjoint((*relations, *resolved)):
        raise ValueError("A held-out relation would be used during optimization")
    contexts = [prefix if relation == CANONICAL else template.replace("{}", "{{}}")
                for prefix, relation, template in zip(PREFIXES, relations, resolved, strict=True)]
    if [outer.format(case["prompt"]) for outer in contexts] != resolved:
        raise ValueError("ROME context expansion differs from frozen rows")

    subject, tok = case["subject"], editor.tok
    target_ids = tok.encode(case["target_new"]["str"], add_special_tokens=False)
    if not target_ids:
        raise ValueError("Target phrase tokenized to an empty sequence")
    prefix_text = tok.decode(target_ids[:-1])
    u_indices = repr_tools.get_words_idxs_in_templates(tok, resolved, [subject] * len(resolved), "last")
    details = []
    for template, relation, author_u in zip(resolved, relations, u_indices, strict=True):
        position, prompt_ids = _subject_index(tok, template, subject)
        teacher_template = template + prefix_text
        author_v = find_fact_lookup_idx(teacher_template, subject, tok, hp.fact_token, verbose=False)
        v_position, teacher_ids = _subject_index(tok, teacher_template, subject)
        if author_u != [position] or author_v != v_position or v_position != position:
            raise ValueError("ROME key or value lookup misses the final subject subtoken")
        if teacher_ids != prompt_ids + target_ids[:-1]:
            raise ValueError("Teacher-forcing target prefix changed the prompt tokenization")
        details.append({
            "relation_template": relation, "resolved_template": template,
            "prompt": template.format(subject), "prompt_token_ids": prompt_ids,
            "key_lookup_index": position, "value_lookup_index": v_position,
            "lookup_token_id": prompt_ids[position], "teacher_input_ids": teacher_ids,
        })

    editor.contexts = contexts
    return {"arm": arm, "cached_contexts": contexts, "training_rows": details,
            "target_ids": target_ids, "subject": subject, "kl_template": "{} is a",
            "maximum_optimizer_steps": hp.v_num_grad_steps,
            "held_out_templates": sorted(held_out)}
