import argparse, ast, json
from openai import OpenAI, BadRequestError

ap = argparse.ArgumentParser()
ap.add_argument('--base-url', default='http://127.0.0.1:11434/v1')
ap.add_argument('--model')
a = ap.parse_args()
client = OpenAI(base_url=a.base_url, api_key='local', timeout=600)
model = a.model or client.models.list().data[0].id

def call(messages, **kw):
    return client.chat.completions.create(model=model, messages=messages, **kw)

messages = [{'role':'user', 'content':'Write a list of unusual Python variable names.'}]
opts = dict(temperature=.7, seed=123, max_completion_tokens=32, reasoning_effort='none',
            presence_penalty=.5, frequency_penalty=.25, extra_body={'min_p':.05, 'repetition_penalty':1.1})
x, y = call(messages, **opts), call(messages, **opts)
assert x.choices[0].message.content == y.choices[0].message.content
print('seed and sampling controls: ok', flush=True)

x = call(messages, temperature=0, max_completion_tokens=16, reasoning_effort='none', stop='!!!',
         logit_bias={'0':100}, extra_body={'min_tokens':2})
assert x.choices[0].message.content == '!!', x
assert x.choices[0].finish_reason == 'stop' and x.usage.completion_tokens == 5, x
print('logit bias, minimum tokens, cross-token stop and usage: ok', flush=True)

try:
    call(messages, max_completion_tokens=1048577)
    raise AssertionError('oversized output limit accepted')
except BadRequestError:
    print('invalid context budget: HTTP 400', flush=True)

context = client.models.list().data[0].model_extra['context_length']
x = call([{'role':'user','content':'Say hi.'}], temperature=0, reasoning_effort='none', max_completion_tokens=context)
assert x.choices[0].finish_reason == 'stop', x
print('output limit past the end of the context: clamped', flush=True)
x = call([{'role':'user','content':'Count from 1 to 400, one number per line, nothing else.'}], temperature=0, reasoning_effort='none')
assert x.choices[0].finish_reason == 'stop' and x.usage.completion_tokens > 1024, x.usage
print('no output limit: the rest of the context,', x.usage.completion_tokens, 'tokens', flush=True)

tools = [{'type':'function','function':{'name':'read_file','description':'Read a file.', 'parameters':{
    'type':'object','properties':{'path':{'type':'string'}},'required':['path']}}},
    {'type':'function','function':{'name':'write_file','description':'Replace a file with complete new contents.', 'parameters':{
    'type':'object','properties':{'path':{'type':'string'},'content':{'type':'string'}},'required':['path','content']}}}]
messages = [{'role':'user','content':'Read calc.py and fix add(a, b) to return a + b. Use read_file first, then write_file. Do not use any other tools.'}]
source, used = 'def add(a, b):\n    return a - b\n', []
for turn in range(6):
    calls, content, usage, finish = {}, '', None, None
    stream = call(messages, tools=tools, temperature=0, reasoning_effort='none', max_completion_tokens=512,
                  stream=True, stream_options={'include_usage':True}, parallel_tool_calls=False)
    for event in stream:
        if event.usage: usage = event.usage
        for choice in event.choices:
            content += choice.delta.content or ''
            finish = choice.finish_reason or finish
            for c in choice.delta.tool_calls or []:
                acc = calls.setdefault(c.index, {'id':'','type':'function','function':{'name':'','arguments':''}})
                if c.id: acc['id'] = c.id
                if c.function:
                    acc['function']['name'] += c.function.name or ''
                    acc['function']['arguments'] += c.function.arguments or ''
    assert usage and usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    print(json.dumps(dict(turn=turn, finish=finish, tools=[c['function']['name'] for c in calls.values()], usage=usage.model_dump())), flush=True)
    if not calls: break
    assert finish == 'tool_calls'
    messages.append({'role':'assistant','content':content or None,'tool_calls':list(calls.values())})
    for c in calls.values():
        f = c['function']; args = json.loads(f['arguments'])
        assert args['path'] == 'calc.py', args
        used.append(f['name'])
        if f['name'] == 'read_file': result = source
        elif f['name'] == 'write_file': source, result = args['content'], 'File written.'
        else: raise AssertionError(f)
        messages.append({'role':'tool','tool_call_id':c['id'],'content':result})
tree = ast.parse(source)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'add')
value = next((n.value for n in fn.body if isinstance(n, ast.Return)), None)
assert used[:2] == ['read_file','write_file'] and isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add), (used, source)
assert isinstance(value.left, ast.Name) and isinstance(value.right, ast.Name) and {value.left.id,value.right.id} == {'a','b'}, source
print('streaming read/write tool loop and corrected code: ok', flush=True)

x = call([{'role':'user','content':'What is 12 times 13? Answer with the integer.'}], temperature=0,
         reasoning_effort='low', max_completion_tokens=512)
assert '156' in (x.choices[0].message.content or ''), x
assert getattr(x.choices[0].message, 'reasoning_content', ''), x
print('reasoning separated from answer: ok', flush=True)

x = call([{'role':'user','content':'How many primes are there below 100? Answer with the integer.'}], temperature=0,
         reasoning_effort='low', max_completion_tokens=512, extra_body={'reasoning_budget_tokens':16})
m = x.choices[0].message
assert m.reasoning_content.rstrip().endswith('based on the thinking directly now.'), x
assert x.usage.completion_tokens_details.reasoning_tokens > 16 and m.content and x.choices[0].finish_reason == 'stop', x
print('thinking budget closes the reasoning:', repr(m.content[:40]), flush=True)
