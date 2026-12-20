# NGX Annual Report Analyst - the Stage 6 app.
# The E10 agent from Stage 5 (Claude Haiku 5.5 + search_reports / calculate / forecast_price) behind a Gradio page.
# It only LOADS the files built in Colab (chunks, FAISS index, prices); it never parses PDFs.
import os, re, ast, json, threading, warnings
from datetime import datetime, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import faiss
import gradio as gr
import anthropic
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from statsmodels.tsa.statespace.sarimax import SARIMAX

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
with open(os.path.join(DATA, 'app_config.json')) as f:
    CFG = json.load(f)

TOP_K, RERANK_POOL = CFG['top_k'], CFG['rerank_pool_app']
HYBRID_DEPTH, RRF_K = CFG['hybrid_depth'], CFG['rrf_k']
SWITCHES, ALIASES, QUERY_PREFIX = CFG['switches'], CFG['aliases'], CFG['query_prefix']
PASSAGE_CHARS = CFG['passage_chars']
MODEL, EFFORT, MAX_TOKENS, MAX_STEPS = CFG['agent_model'], CFG['agent_effort'], CFG['agent_max_tokens'], CFG['max_steps']
PRICE = tuple(CFG['price'])
DAILY_BUDGET_USD = float(os.environ.get('DAILY_BUDGET_USD', CFG['daily_budget_usd']))   # a Space variable overrides it
MAX_QUESTION_CHARS = 500


def read_csv_any(path):
    try:
        return pd.read_csv(path, encoding='utf-8')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='cp1252')


# =============================== 1. Retrieval: the best pipeline (E5) ===============================
df = pd.read_parquet(os.path.join(DATA, 'chunks.parquet'))
chunk_text = df['text'].tolist()
chunk_company = df['company'].to_numpy()
chunk_year = df['year'].astype(int).to_numpy()

embedder = SentenceTransformer(CFG['embed_model'], device='cpu')
index = faiss.read_index(os.path.join(DATA, 'faiss.index'))
assert index.ntotal == len(df), 'chunks.parquet and faiss.index do not match'
reranker = CrossEncoder(CFG['reranker'], device='cpu', max_length=512) if SWITCHES.get('rerank') else None


def tokenize(s):
    return re.findall(r'[a-z0-9]+', s.lower())


bm25 = BM25Okapi([tokenize(t) for t in chunk_text])


def detect_filters(question):
    q = question.lower()
    companies = [c for c, names in ALIASES.items() if any(n in q for n in names)]
    years = sorted({int(y) for y in re.findall(r'\b(20\d\d)\b', question)})
    return companies, years


def allowed_mask(question, companies=None, years=None):
    found_companies, found_years = detect_filters(question)
    companies, years = companies or found_companies, years or found_years
    ok = np.ones(len(df), dtype=bool)
    if companies:
        ok &= np.isin(chunk_company, companies)
    if years:
        ok &= np.isin(chunk_year, years) | np.isin(chunk_year - 1, years)
    return ok


def candidate_ids(question, n, companies=None, years=None):
    q = embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
    dense = index.search(np.asarray(q, dtype='float32'), index.ntotal)[1][0]
    sparse = np.argsort(-bm25.get_scores(tokenize(question))) if SWITCHES.get('hybrid') else None
    if SWITCHES.get('use_filter') or companies or years:
        ok = allowed_mask(question, companies, years)
        dense = dense[ok[dense]]
        if sparse is not None:
            sparse = sparse[ok[sparse]]
    if sparse is not None:
        fused = {}
        for ranked in (dense[:HYBRID_DEPTH].tolist(), sparse[:HYBRID_DEPTH].tolist()):
            for rank, i in enumerate(ranked):
                fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)[:n]
    return dense[:n].tolist()


def retrieve(question, k=TOP_K, companies=None, years=None, pool=None):
    # Top-k chunks as (chunk dict, score). `pool` = how many candidates the reranker re-scores
    pool = pool or RERANK_POOL
    if reranker is not None:
        ids = candidate_ids(question, max(pool, k), companies, years)
        if not ids:
            return []
        scores = reranker.predict([(question, chunk_text[i]) for i in ids], batch_size=32)
        order = np.argsort(scores)[::-1][:k]
        picked = [(ids[j], float(scores[j])) for j in order]
    else:
        picked = [(i, 1 / (r + 1)) for r, i in enumerate(candidate_ids(question, k, companies, years))]
    return [(df.iloc[i].to_dict(), s) for i, s in picked]


# =============================== 2. The three tools (Stage 5, unchanged) ===============================
COMPANY_NAMES = {'DANGCEM': 'Dangote Cement', 'ZENITHBANK': 'Zenith Bank', 'STANBIC': 'Stanbic IBTC'}
AVAILABLE = ', '.join(f'{name} ({t})' for t, name in COMPANY_NAMES.items())
REPORT_YEARS = sorted(set(chunk_year.tolist()))
_search_cache = {}


def resolve_company(name):
    if name is None or str(name).strip() == '':
        return None
    n = str(name).strip()
    if n.upper() in COMPANY_NAMES:
        return n.upper()
    for t, names in ALIASES.items():
        if any(a in n.lower() for a in names):
            return t
    return 'UNKNOWN'


def search_reports(query: str, company: str = None, year: int = None) -> str:
    t = resolve_company(company)
    if t == 'UNKNOWN':
        return f"No annual reports for '{company}'. Available: {AVAILABLE}."
    try:
        y = int(year) if year not in (None, '') else None
    except (TypeError, ValueError):
        return 'error: year must be a number such as 2025'
    key = (str(query), t, y)
    if key not in _search_cache:
        if len(_search_cache) > 1000:
            _search_cache.clear()
        _search_cache[key] = retrieve(str(query), TOP_K, companies=[t] if t else None, years=[y] if y else None)
    hits = _search_cache[key]
    if not hits:
        return (f'No passages found for this company/year. The reports cover the financial years '
                f'{min(REPORT_YEARS) - 1}-{max(REPORT_YEARS)} for {AVAILABLE}.')
    return '\n\n'.join(f"({h['company']} {h['year']}, p.{h['page']}) {h['text'][:PASSAGE_CHARS]}" for h, _ in hits)


def calculate(expression: str) -> str:
    expr = str(expression).replace(',', '')
    if not re.fullmatch(r'[0-9\.\s\+\-\*/\(\)]+', expr) or '**' in expr:
        return 'error: only numbers and + - * / ( ) are allowed'
    try:
        return str(round(eval(expr, {'__builtins__': {}}, {}), 4))
    except (SyntaxError, ZeroDivisionError, TypeError) as e:
        return f'error: {type(e).__name__} in {expr!r}'


PRICES_DIR = os.path.join(DATA, 'prices')
SARIMA_PARAMS = read_csv_any(os.path.join(PRICES_DIR, 'current_model_parameters.csv')).set_index('stock')
_forecast_cache = {}


def monthly_closes(ticker):
    p = read_csv_any(os.path.join(PRICES_DIR, f'{ticker}.csv'))[['trade_date', 'close_price']].dropna()
    p['trade_date'] = pd.to_datetime(p['trade_date'])
    p = p.sort_values('trade_date')
    return p.groupby(p['trade_date'].dt.to_period('M')).tail(1).set_index('trade_date')['close_price']


def forecast_numbers(ticker, months):
    if (ticker, months) not in _forecast_cache:
        series = monthly_closes(ticker)
        prm = SARIMA_PARAMS.loc[ticker]
        order, seasonal = ast.literal_eval(prm['order']), ast.literal_eval(prm['seasonal_order'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = SARIMAX(series.values, order=order, seasonal_order=seasonal).fit(disp=False)
        fc = fit.get_forecast(months)
        ci = np.asarray(fc.conf_int(alpha=0.05))
        start = series.index[-1].to_period('M') + 1
        _forecast_cache[(ticker, months)] = {
            'ticker': ticker, 'last_date': series.index[-1].date().isoformat(), 'last_close': float(series.iloc[-1]),
            'months': [str(m) for m in pd.period_range(start, periods=months, freq='M')],
            'mean': [float(x) for x in np.asarray(fc.predicted_mean)],
            'low': ci[:, 0].tolist(), 'high': ci[:, 1].tolist(),
            'order': order, 'seasonal_order': seasonal, 'rmse': float(prm['rmse']), 'r2': float(prm['r2_score'])}
    return _forecast_cache[(ticker, months)]


def forecast_price(ticker: str, months: int = 3) -> str:
    t = resolve_company(ticker)
    if t in (None, 'UNKNOWN') or t not in SARIMA_PARAMS.index or not os.path.exists(os.path.join(PRICES_DIR, f'{t}.csv')):
        return f"error: no price data or SARIMA model for '{ticker}'. Available tickers: DANGCEM, ZENITHBANK, STANBIC."
    try:
        months = int(months)
    except (TypeError, ValueError):
        return 'error: months must be a whole number from 1 to 12'
    if not 1 <= months <= 12:
        return 'error: months must be a whole number from 1 to 12'
    r = forecast_numbers(t, months)
    lines = [f"SARIMA forecast of the monthly closing share price of {t} (naira).",
             f"Model: order {r['order']}, seasonal order {r['seasonal_order']}; on its 10 test months "
             f"RMSE = N{r['rmse']:,.2f}, R2 = {r['r2']:.2f}.",
             f"Latest closing price: N{r['last_close']:,.2f} on {r['last_date']}."]
    lines += [f"{m}: N{v:,.2f} (95% interval N{lo:,.2f} to N{hi:,.2f})"
              for m, v, lo, hi in zip(r['months'], r['mean'], r['low'], r['high'])]
    lines.append('A statistical forecast from past prices only; not investment advice.')
    return '\n'.join(lines)


TOOLS = {'search_reports': search_reports, 'calculate': calculate, 'forecast_price': forecast_price}

# =============================== 3. Claude, with a daily spending cap ===============================
_client = None
_spend = {'day': None, 'usd': 0.0}
_lock = threading.Lock()                 # one question at a time: keeps the spending total exact


class BudgetExceeded(Exception):
    pass


def client():
    global _client
    if _client is None:
        key = os.environ.get('ANTHROPIC_API_KEY')
        if not key:
            raise RuntimeError('The app has no API key. (Owner: add ANTHROPIC_API_KEY as a Space secret.)')
        _client = anthropic.Anthropic(api_key=key)
    return _client


def spent_today():
    today = datetime.now(timezone.utc).date().isoformat()
    if _spend['day'] != today:
        _spend.update(day=today, usd=0.0)
    return _spend['usd']


def claude(**kw):
    if spent_today() >= DAILY_BUDGET_USD:
        raise BudgetExceeded
    r = client().messages.create(model=MODEL, max_tokens=MAX_TOKENS, output_config={'effort': EFFORT}, **kw)
    _spend['usd'] += r.usage.input_tokens / 1e6 * PRICE[0] + r.usage.output_tokens / 1e6 * PRICE[1]
    return r


def text_of(r):
    return '\n'.join(b.text for b in r.content if b.type == 'text').strip()


# =============================== 4. The agent (E10, unchanged) ===============================
INTRO = f"""You are a financial analyst for companies listed on the Nigerian Exchange (NGX). You answer questions
by using tools. Data available: the annual reports of {AVAILABLE} for the financial years
{min(REPORT_YEARS) - 1}-{max(REPORT_YEARS)}, and share prices with a SARIMA forecasting model for the same three tickers."""

RULES = """RULES
- Use figures only from tool results. Never guess a number.
- Do ALL arithmetic (growth rates, ratios, margins, yields, differences) with the calculate tool, never in your
  head, even simple sums. 400 kobo = N4.00.
- Cite each figure from the reports with its source exactly as written before the passage, e.g. (DANGCEM 2025, p.21).
  Use Group figures unless the question asks for Company or Bank figures.
- Round calculated results to 2 decimal places.
- If the tools do not give you the answer, reply: "I could not find this in the reports."
- When you give a forecast, say it comes from a SARIMA model of past monthly prices, give the date of the latest
  price, and say it is not investment advice.
- Keep the final answer short: 1-4 sentences."""

TOOL_SPECS = [
    {'name': 'search_reports',
     'description': 'Search the NGX annual reports. Returns up to 5 passages; each starts with its source, '
                    'e.g. (ZENITHBANK 2025, p.110). Use company and year to search one report.',
     'input_schema': {'type': 'object', 'properties': {
         'query': {'type': 'string', 'description': 'What to look for, e.g. "profit before tax"'},
         'company': {'type': 'string', 'description': 'Ticker: DANGCEM, ZENITHBANK or STANBIC'},
         'year': {'type': 'integer', 'description': 'The financial year, e.g. 2025'}},
         'required': ['query']}},
    {'name': 'calculate',
     'description': 'Evaluate arithmetic with numbers and + - * / ( ) only, e.g. "(412.6 - 330.1) / 330.1 * 100". '
                    'Use it for every calculation.',
     'input_schema': {'type': 'object', 'properties': {'expression': {'type': 'string'}},
                      'required': ['expression']}},
    {'name': 'forecast_price',
     'description': 'SARIMA forecast of the monthly closing share price for DANGCEM, ZENITHBANK or STANBIC. '
                    'Also returns the latest closing price and its date.',
     'input_schema': {'type': 'object', 'properties': {
         'ticker': {'type': 'string'},
         'months': {'type': 'integer', 'description': 'Months ahead, 1-12 (default 3)'}},
         'required': ['ticker']}},
]
SYSTEM_NATIVE = INTRO + '\n\n' + RULES


def run_tool(name, args, calls):
    if name not in TOOLS:
        result = f'error: unknown tool {name!r}. Tools: {", ".join(TOOLS)}'
    elif not isinstance(args, dict):
        result = 'error: the tool input must be a JSON object'
    else:
        try:
            result = str(TOOLS[name](**args))
        except TypeError as e:
            result = f'error: wrong arguments for {name}: {e}'
    calls.append({'tool': name, 'args': args, 'result': result})
    return result


def run_agent(question, max_steps=MAX_STEPS):
    # Returns (answer, calls). The loop is Stage 5's run_agent_native.
    calls = []
    messages = [{'role': 'user', 'content': question}]
    for _ in range(max_steps):
        r = claude(system=SYSTEM_NATIVE, tools=TOOL_SPECS, messages=messages)
        messages.append({'role': 'assistant', 'content': r.content})
        if r.stop_reason != 'tool_use':
            answer = text_of(r)
            if r.stop_reason in ('refusal', 'max_tokens'):
                answer = answer or 'Sorry, I could not answer this question.'
            return answer, calls
        results = []
        for b in r.content:
            if b.type == 'tool_use':
                out = run_tool(b.name, b.input, calls)
                results.append({'type': 'tool_result', 'tool_use_id': b.id, 'content': out,
                                'is_error': out.startswith('error')})
        messages.append({'role': 'user', 'content': results})
    return 'Sorry, this question needed too many steps. Try asking about one figure at a time.', calls


# =============================== 5. Linked citations and the page ===============================
CITE = re.compile(r'\((DANGCEM|ZENITHBANK|STANBIC) (20\d\d), p\.\s?(\d+)\)')
FILE_PREFIX = '/gradio_api/file=' if int(gr.__version__.split('.')[0]) >= 5 else '/file='
REPORTS = {k: os.path.join(HERE, v) for k, v in CFG['reports'].items()}
KNOWN_REPORTS = set(zip(chunk_company.tolist(), chunk_year.tolist()))
gr.set_static_paths(paths=[os.path.join(HERE, 'reports')])     # serve the PDFs (read-only)


def page_url(company, year, page):
    path = REPORTS.get(f'{company} {year}')
    return f'{FILE_PREFIX}{quote(path)}#page={page}' if path and os.path.exists(path) else None


def link_citations(text):
    def sub(m):
        url = page_url(*m.groups())
        return f'[{m.group(0)}]({url})' if url else m.group(0)
    return CITE.sub(sub, text)


def sources_md(answer):
    seen, lines = set(), []
    for c, y, p in CITE.findall(answer):
        if (c, int(y)) in KNOWN_REPORTS and (c, y, p) not in seen:      # skip citations of reports we don't have
            seen.add((c, y, p))
            url = page_url(c, y, p)
            label = f'{COMPANY_NAMES[c]} {y} annual report, page {p}'
            lines.append(f'- [{label}]({url})' if url else f'- {label}')
    return '\n'.join(lines)


def trace_md(calls):
    if not calls:
        return 'No tools were called.'
    out = []
    for n, c in enumerate(calls, 1):
        args = ', '.join(f'{k}={v!r}' for k, v in c['args'].items()) if isinstance(c['args'], dict) else c['args']
        res = c['result']
        if c['tool'] == 'search_reports':
            pages = [f'{a} {b} p.{p}' for a, b, p in CITE.findall(res)]
            res = ('passages from ' + ', '.join(pages)) if pages else res
        elif c['tool'] == 'forecast_price':
            res = ' / '.join(res.splitlines()[2:-1]) or res
        out.append(f'{n}. **{c["tool"]}**({args})  \n   → {res[:400]}')
    return '\n'.join(out)


BUDGET_MSG = ('The demo has reached its daily usage limit (it runs on a small API budget). '
              'Please try again tomorrow. Answers resume at midnight UTC.')


def ask(question):
    q = (question or '').strip()
    if not q:
        return 'Type a question about the annual reports of Dangote Cement, Zenith Bank or Stanbic IBTC.', ''
    if len(q) > MAX_QUESTION_CHARS:
        return f'Please keep the question under {MAX_QUESTION_CHARS} characters.', ''
    with _lock:
        try:
            answer, calls = run_agent(q)
        except BudgetExceeded:
            return BUDGET_MSG, ''
        except anthropic.APIError as e:
            return f'The language model is not available right now ({type(e).__name__}). Please try again later.', ''
        except RuntimeError as e:
            return str(e), ''
    sources = sources_md(answer)
    text = link_citations(answer)
    if sources:
        text += f'\n\n**Sources**\n{sources}'
    return text, trace_md(calls)


H = CFG['headline']
HEADER = f"""# NGX Annual Report Analyst
Ask about the audited annual reports of **Dangote Cement, Zenith Bank and Stanbic IBTC** (financial years
{min(REPORT_YEARS) - 1}–{max(REPORT_YEARS)}). An AI agent searches the reports, does the arithmetic with a calculator
tool, and can add a SARIMA share-price forecast. Every figure is cited with a link to its page."""

NOTE = f"""⚠️ Answers come from the reports and may contain errors: check the linked page. Forecasts are statistical
projections from past prices, **not investment advice**.

<small>On a hand-labelled test set of {H['n_questions']} questions the agent's answers were judged correct
{H['judge_accuracy']:.0%} of the time, and it solved {H['s5_correct']:.0%} of {H['n_stage5']} multi-step calculation
and forecast questions. Built with Claude Haiku 5.5, bge-small + BM25 hybrid search, a cross-encoder reranker, and
Gradio.</small>"""

EXAMPLES = [
    "What was Zenith Bank's profit before tax in 2025?",
    "By what percentage did Dangote Cement's profit for the year grow from 2024 to 2025?",
    "How many times larger were Zenith Bank's total assets than Stanbic IBTC's at the end of 2025?",
    "What dividend yield does Stanbic IBTC's recommended 2025 final dividend give at the latest share price?",
    "What does the SARIMA model forecast for Dangote Cement's share price over the next 3 months?",
]

with gr.Blocks(title='NGX Annual Report Analyst') as demo:
    gr.Markdown(HEADER)
    box = gr.Textbox(label='Ask about NGX annual reports', lines=2,
                     placeholder="e.g. What was Stanbic IBTC's return on equity in 2025?")
    btn = gr.Button('Ask', variant='primary')
    out = gr.Markdown()
    with gr.Accordion('How the agent worked it out (tool calls)', open=False):
        steps = gr.Markdown()
    gr.Examples(examples=EXAMPLES, inputs=box)
    gr.Markdown(NOTE)
    btn.click(ask, inputs=box, outputs=[out, steps])
    box.submit(ask, inputs=box, outputs=[out, steps])

if __name__ == '__main__':
    demo.launch()
