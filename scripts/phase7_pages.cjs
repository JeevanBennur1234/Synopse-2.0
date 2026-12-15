const {chromium}=require(process.env.PW_CORE || 'playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try {
 const page=await browser.newPage({viewport:{width:390,height:844}});
 await page.goto('http://127.0.0.1:18762/');
 await page.locator('input[type=file]').first().setInputFiles('dataset/clean/bank_statement_clean_01.pdf');
 const response=page.waitForResponse(r=>r.url().endsWith('/analyze'));
 await page.getByRole('button',{name:'Analyze Document'}).click();
 const job=(await (await response).json()).job_id;
 await page.getByRole('region',{name:'Verification workspace'}).waitFor({timeout:150000});
 await page.getByRole('button',{name:'Next page'}).click();
 await page.getByAltText('Document page 2').waitFor();
 await page.getByRole('button',{name:'Zoom in'}).click();
 await page.getByRole('button',{name:'Text',exact:true}).click();
 assert.match(await page.getByRole('region',{name:'Verification workspace'}).innerText(),/Page 2/);
 await page.getByRole('button',{name:'Previous page'}).click();
 await page.getByAltText('Document page 1').waitFor();
 assert.equal((await page.request.delete('http://127.0.0.1:18762/api/jobs/'+job)).status(),200);
 console.log('Mobile pagination, text, zoom, deletion passed');
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});