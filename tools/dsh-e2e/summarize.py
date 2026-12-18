#!/usr/bin/env python3
"""Summarize one `dsh --profile headless --json` run file: tool calls, timing, payload sizes and the final text.

Usage: summarize.py <run.jsonl> [--raw] [--full-final]
"""
import json, sys

def main():
    path = sys.argv[1]
    raw = '--raw' in sys.argv
    full_final = '--full-final' in sys.argv
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        t = d.get('type')
        if t == 'tool_call':
            print(f"TOOL_CALL {d.get('tool')} input={json.dumps(d.get('input'), ensure_ascii=False)}")
        elif t == 'tool_result':
            res = d.get('result', '')
            st = d.get('status')
            print(f"TOOL_RESULT status={st} bytes={len(res)}")
            if isinstance(res, str) and not res.lstrip().startswith(("{", "[")):
                # Default output is now a Markdown text block (the JSON view
                # lives in structuredContent, which the harness does not echo).
                print("  markdown:", res[:1000])
                continue
            try:
                parsed = json.loads(res)
                print("  top keys:", sorted(parsed.keys()))
                for k in ('elapsed_ms', 'lang', 'freshness_applied', 'engines_used', 'engines_failed', 'rerank', 'cached'):
                    if k in parsed:
                        print(f"  {k}: {json.dumps(parsed[k], ensure_ascii=False)}")
                for k in ('results', 'items', 'papers', 'articles', 'snapshots', 'hits', 'docs', 'items'):
                    if isinstance(parsed.get(k), list):
                        print(f"  {k}: {len(parsed[k])} items")
                        for i, it in enumerate(parsed[k][:8]):
                            if isinstance(it, dict):
                                print("   ", i+1, json.dumps({kk: (str(vv)[:150] if not isinstance(vv, (int, float, bool, type(None))) else vv) for kk, vv in it.items() if kk in ('title','url','link','published','engine','source','id','name','score','rerank_score','summary','snippet','text','date','updated','kind','repo')}, ensure_ascii=False))
                if raw:
                    print("  RAW:", res[:4000])
            except Exception as e:
                print("  (not json):", res[:400], e)
        elif t == 'final':
            txt = d.get('text', '')
            print("FINAL:", txt if full_final else txt[:1500])
        elif t == 'status' and d.get('phase') == 'step_end':
            u = d.get('usage', {})
            print(f"  step {d.get('step')} usage total={u.get('totalTokens')} in={u.get('inputTokens')} out={u.get('outputTokens')}")
        elif t == 'error':
            print("ERROR:", json.dumps(d, ensure_ascii=False)[:800])

if __name__ == '__main__':
    main()
