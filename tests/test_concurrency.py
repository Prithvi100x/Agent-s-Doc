from concurrent.futures import ThreadPoolExecutor

import agentsdoc


def test_parallel_first_use_on_fresh_db():
    def one(i):
        with agentsdoc.run(agent="demo", task_type="t", seed=str(i)) as r:
            r.client().chat.completions.create(model="small", messages=[{"role": "user", "content": "hi"}])
        return r.id
    with ThreadPoolExecutor(8) as ex:
        ids = list(ex.map(one, range(16)))
    assert len(set(ids)) == 16
